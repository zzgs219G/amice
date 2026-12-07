//! `vm_virtualize` pass 的 LLVM 侧接入层。
//!
//! # 主流程
//! - 读取全局配置、环境变量和函数注解，决定哪些函数启用 VMP。
//! - 加载并校验 profile，然后把 LLVM 函数 lowering 成 `amice-vm` 的 VM IR。
//! - 将 VM IR 编码成 bytecode，并按 profile scope 生成 per-function 或 module 级 bytecode blob。
//! - 生成 runtime/native-call thunk，并把原函数替换成 call dispatcher 或 inline dispatch CFG 的 wrapper。
//!
//! # 关键约束
//! 不支持的函数不能被半改写。`prepare_virtualization` 之前的检查、translator 的 `bail!`、
//! profile verifier 的错误都会被 pass 捕获为 safe-skip，原函数保持不变。

mod runtime;
mod translator;

use crate::config::{Config, VmVirtualizeConfig};
use crate::pass_registry::{AmiceFunctionPass, AmicePass, AmicePassFlag};
use amice_llvm::inkwell2::{BuilderExt, FunctionExt, ModuleExt};
use amice_llvm::{const_array, ptr_type};
use amice_macro::amice;
use amice_plugin::PreservedAnalyses;
use amice_plugin::inkwell::AddressSpace;
use amice_plugin::inkwell::attributes::{Attribute, AttributeLoc};
use amice_plugin::inkwell::llvm_sys::core::{
    LLVMGetFirstUse, LLVMGetNextUse, LLVMGetNumOperands, LLVMGetOperand, LLVMGetUser, LLVMGetValueName2,
    LLVMIsACallInst, LLVMSetOperand, LLVMSetValueName2,
};
use amice_plugin::inkwell::module::{Linkage, Module};
use amice_plugin::inkwell::types::{AsTypeRef, BasicMetadataTypeEnum, BasicTypeEnum};
use amice_plugin::inkwell::values::{
    AsValueRef, BasicMetadataValueEnum, BasicValueEnum, CallSiteValue, FunctionValue, GlobalValue, UnnamedAddress,
};
use amice_vm::bytecode::BytecodeEncoder;
use amice_vm::runtime::RuntimeEntry;
use amice_vm::verify::verify_profile;
use amice_vm::{
    BytecodeImage, HOST_VM_MAX_ARGS, NATIVE_CALL_MAX_ARGS, NATIVE_CALL_MAX_RETURNS, ProfilePackage, RuntimeScope,
};
use anyhow::Context;
use std::collections::BTreeSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

#[amice(
    priority = 955,
    name = "VmVirtualize",
    flag = AmicePassFlag::OptimizerLast | AmicePassFlag::FunctionLevel,
    config = VmVirtualizeConfig,
)]
#[derive(Default)]
pub struct VmVirtualize {}

impl AmicePass for VmVirtualize {
    fn init(&mut self, cfg: &Config, _flag: AmicePassFlag) {
        self.default_config = cfg.vm_virtualize.clone();
    }

    fn do_pass(&self, module: &mut Module<'_>) -> anyhow::Result<PreservedAnalyses> {
        // 先快照函数列表，再开始改写模块。后续会新增 wrapper/runtime/thunk，如果边遍历边插入，
        // 新增的 AMICE 内部函数可能被同一轮 pass 再次处理。
        let functions = module
            .get_functions()
            .into_iter()
            .filter(|function| !function.is_undef_function() && !function.is_llvm_function())
            .collect::<Vec<_>>();
        let mut changed = false;
        let mut prepared_virtualizations = Vec::new();

        for function in functions {
            if is_amice_vm_symbol(function) {
                continue;
            }

            // ── JNI 边界函数必须跳过（2026-11-11，本 fork 新增）──────────
            //
            // 为什么：AMICE_VM_VIRTUALIZE=true 是【全局开关】，它让每个函数
            // 的 cfg.enable 都为 true（default_config 直接传给无注解的函数）。
            // 于是 JNI_OnLoad 也会被 VMP —— 而它由 ART 在 dlopen 完成后
            // 立即调用，是 JNI 注册链的根。实测后果（真机，nox 锁箱 + VMP）：
            //   FATAL SIGSEGV / SEGV_ACCERR，tid=DefaultDispatch
            //   崩溃点在应用启动页加载到一半时（业务代码首次执行）
            // 同一份代码不开 VMP 则完全正常（进程存活、签名校验通过）。
            //
            // 判据：函数名含 JNI_OnLoad / JNI_OnUnload。
            // 它们是 ART 在 dlopen 完成后按【名字】直接调用的生命周期入口，
            // 不是普通函数 —— 虚拟化会改变调用约定，ART 那边不知道。
            //
            // 注：has_unsupported_function_uses 之所以没拦住 JNI_OnLoad，
            // 是因为它的地址在这个编译单元内没被显式取用（ART 是运行期
            // dlsym 找的），静态分析看不到那个 use。
            {
                let name = function.get_name().to_string_lossy();
                // ⚠️ 只排除 JNI_OnLoad / JNI_OnUnload，【不排除 Java_*】。
                //    Java_* 是 JNI 短名绑定的业务入口，也是我们想 VMP 的目标
                //    （当前它们因寄存器预算被跳过，但那是另一回事，
                //    不能在这里一刀切禁掉，否则以后永远没机会）。
                if name.contains("JNI_OnLoad") || name.contains("JNI_OnUnload") {
                    debug!("skip JNI lifecycle function: {name:?}");
                    continue;
                }
            }

            let cfg = self.parse_function_annotations(module, function)?;
            if !cfg.enable {
                continue;
            }

            // ── 只处理显式注解的函数（2026-11-11，本 fork 新增）──────────
            //
            // 背景：AMICE_VM_VIRTUALIZE=true 是全局开关，default_config.enable
            // 会传给每个无注解的函数（见 amice-macro/src/lib.rs:151-155），
            // 于是【所有函数】都成了 VMP 候选 —— 包括第三方库辅助函数、
            // dex2c 引擎的几十个 helper。实测后果（本项目真机包）：
            //   只 sigcheck+vmp:              .text 180,836 / 43 个函数
            //   sigcheck+dex2c+stringenc+vmp: .text 648,176 / 130 个函数
            // dex2c 引入 87 个辅助函数全被当候选处理，.text 白涨 467KB，
            // 且应用启动即栈溢出（一堆没必要的 runtime 副本 + 深调用链）。
            //
            // 修法：设 AMICE_VM_ONLY_ANNOTATED=1 时，只有函数自身带
            // annotate("+vm_virtualize") / ("+vmp") 才 virtualize。
            // 未设该变量时保持上游行为（全局开关 = 全部虚拟化）。
            //
            // 为什么用环境变量而不是改默认：保持对上游的兼容 ——
            // 别人依赖「AMICE_VM_VIRTUALIZE=true 就全量 VMP」这个语义。
            if std::env::var("AMICE_VM_ONLY_ANNOTATED")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
                .unwrap_or(false)
            {
                let annotated = module
                    .read_function_annotate(function)
                    .map(|exprs| {
                        let joined = exprs.join(" ");
                        joined.contains("+vm_virtualize")
                            || joined.contains("+vmp")
                            || joined.contains("vm_virtualize=1")
                            || joined.contains("vm_virtualize=true")
                    })
                    .unwrap_or(false);
                if !annotated {
                    continue;
                }
            }

            // 准备阶段只做“可失败但不改模块语义”的工作：profile 校验、LLVM→VM IR lowering、
            // bytecode 编码。只有这些全部成功后才进入真正的 wrapper/runtime 改写。
            match prepare_virtualization(module, function, &cfg) {
                Ok(prepared) => {
                    prepared_virtualizations.push(prepared);
                    changed = true;
                },
                Err(err) => {
                    // 为什么从 debug! 提到 info!（2026-11-14 本 fork 新增）：
                    //
                    // 此前被 VMP 跳过的函数在 CI 日志里【完全看不到】——
                    // debug 级默认不输出。后果是"以为 VMP 保护了，实际漏了"：
                    // 实测 dex2c 的 4 个业务方法全部因寄存器预算被跳过，
                    // 构建全绿、产物正常，只有读源码的人知道它们没被保护。
                    //
                    // 现在打到 info 级，构建日志里能直接 grep 出完整清单：
                    //     [amice] VMP skipped: Java_xxx_onCreate (function has ...)
                    // 让 AI 和人都【不用反汇编产物】就能判断哪些函数没有保护，
                    // 也便于统计"VMP 实际生效 N 个 / 跳过 M 个"。
                    //
                    // ⚠️ 用 info 而非 warn：跳过是预期行为（不是异常），
                    //    用 warn 会让正常构建看起来有问题。
                    log::info!("[amice] VMP skipped: {:?} ({err:#})", function.get_name());
                },
            }
        }

        if !prepared_virtualizations.is_empty() {
            apply_descriptor_virtualizations(module, prepared_virtualizations)?;
        }

        if changed {
            Ok(PreservedAnalyses::None)
        } else {
            Ok(PreservedAnalyses::All)
        }
    }
}

struct PreparedVirtualization<'ctx> {
    // 仍指向原 LLVM 函数；真正改写时会把它改名为 private body，再补一个同名 wrapper。
    original: FunctionValue<'ctx>,
    // 这里保留完整 profile，是因为 runtime/bytecode/wrapper 三处都要读取 ABI 和 scope。
    profile: ProfilePackage,
    // translator 提取出的宿主 ABI 视图，wrapper 用它把参数/返回值和 i64 VM ABI 互转。
    signature: translator::FunctionSignature,
    // 被 VM bytecode 中 call_native 指令引用的真实 LLVM callee 列表。
    native_calls: Vec<translator::NativeCallTarget<'ctx>>,
    // 已编码的 bytecode package，包含 header、const_pool、code、reloc 四类数据。
    bytecode: BytecodeImage,
    // 由源函数名清洗出的符号后缀，避免 LLVM symbol 里出现不适合内部符号的字符。
    safe_name: String,
}

fn prepare_virtualization<'ctx>(
    module: &mut Module<'ctx>,
    function: FunctionValue<'ctx>,
    cfg: &VmVirtualizeConfig,
) -> anyhow::Result<PreparedVirtualization<'ctx>> {
    // 如果函数地址被非直接 call 使用，wrapper 替换无法保证所有 use 都被安全 retarget。
    // annotation metadata 是例外：它只服务配置读取，不代表运行期地址泄露。
    if has_unsupported_function_uses(function) {
        anyhow::bail!("function has non-call address uses");
    }

    let mut profile = load_profile(cfg)?;
    if let Some(scope) = cfg.runtime_scope {
        profile.runtime.scope = scope;
    }
    if let Some(emit_markers) = cfg.emit_markers {
        profile.runtime.emit_markers = emit_markers;
    }
    verify_profile(&profile)?;

    let translator::VmTranslation {
        function: vm_function,
        signature,
        native_calls,
    } = translator::translate_function(
        module,
        function,
        &profile.abi,
        &profile.lowering,
        &profile.isa,
        profile.runtime.emit_markers,
    )?;
    ensure_abi_covers_signature(&profile, &signature)?;
    if cfg.dump_lowering {
        debug!("lowering for {:?}: {vm_function:#?}", function.get_name());
    }

    let bytecode = BytecodeEncoder::new(&profile).encode(&vm_function)?;
    if cfg.dump_bytecode {
        debug!(
            "bytecode for {:?}: key=0x{:016x}, package_bytes={}, code_bytes={}, dump:\n{}",
            function.get_name(),
            bytecode.key,
            bytecode.bytes.len(),
            bytecode.code_len,
            bytecode.debug_dump
        );
    }

    let safe_name = safe_symbol_suffix(&vm_function.name);
    Ok(PreparedVirtualization {
        original: function,
        profile,
        signature,
        native_calls,
        bytecode,
        safe_name,
    })
}

fn apply_descriptor_virtualizations<'ctx>(
    module: &mut Module<'ctx>,
    prepared: Vec<PreparedVirtualization<'ctx>>,
) -> anyhow::Result<()> {
    if prepared.is_empty() {
        return Ok(());
    }

    let mut groups: Vec<Vec<PreparedVirtualization<'ctx>>> = Vec::new();
    for item in prepared {
        if let Some(group) = groups.iter_mut().find(|group| group[0].profile == item.profile) {
            group.push(item);
        } else {
            groups.push(vec![item]);
        }
    }

    for group in groups {
        apply_descriptor_group(module, group)?;
    }

    Ok(())
}

fn apply_descriptor_group<'ctx>(
    module: &mut Module<'ctx>,
    prepared: Vec<PreparedVirtualization<'ctx>>,
) -> anyhow::Result<()> {
    let profile = prepared
        .first()
        .map(|item| item.profile.clone())
        .context("descriptor group must not be empty")?;
    let emit_markers = profile.runtime.emit_markers;
    let safe_names = prepared.iter().map(|item| item.safe_name.as_str()).collect::<Vec<_>>();
    let group_suffix = descriptor_group_suffix(&profile, &safe_names);
    let (bytecode_bytes, bytecode_placements) = module_runtime_bytecode_blob(&prepared);
    let native_bases = module_native_bases(&prepared);
    let bytecode_global = emit_runtime_bytecode_global(module, &group_suffix, &bytecode_bytes, emit_markers)?;
    let native_table_global = emit_module_native_call_table(module, &group_suffix, &prepared, emit_markers)?;
    let descriptor_seed = descriptor_table_seed(&profile, &safe_names);
    let descriptor_global = emit_descriptor_table(
        module,
        &group_suffix,
        &prepared,
        &bytecode_placements,
        &native_bases,
        descriptor_seed,
        emit_markers,
    )?;

    if emit_markers {
        for item in &prepared {
            if profile.bytecode.scope == RuntimeScope::Func {
                let _bytecode_debug_global = emit_bytecode_global(module, &item.safe_name, &item.bytecode, true)?;
            }
            let _meta_global = emit_marker_global(module, &item.safe_name)?;
        }
    }

    let descriptor_data = runtime::DescriptorRuntimeData {
        bytecode_global,
        descriptor_global,
        descriptor_words: (prepared.len() * runtime::DESCRIPTOR_FIELD_COUNT) as u32,
        native_table_global,
        descriptor_count: prepared.len(),
        seed: descriptor_seed,
    };
    let shared_runtime_opcodes = prepared
        .iter()
        .flat_map(|item| item.bytecode.used_opcodes.iter().copied())
        .collect::<BTreeSet<_>>();

    match profile.runtime.entry {
        RuntimeEntry::Call => {
            let mut emitted = Vec::with_capacity(prepared.len());
            let shared_runtime = uses_shared_module_runtime(&profile);
            for (fn_index, prepared) in prepared.into_iter().enumerate() {
                let used_opcodes = if shared_runtime {
                    &shared_runtime_opcodes
                } else {
                    &prepared.bytecode.used_opcodes
                };
                let runtime_suffix = if shared_runtime {
                    group_suffix.as_str()
                } else {
                    prepared.safe_name.as_str()
                };
                let handler_salt = if shared_runtime {
                    "module"
                } else {
                    prepared.safe_name.as_str()
                };
                let dispatch = runtime::emit_runtime(
                    module,
                    &profile,
                    runtime_suffix,
                    handler_salt,
                    used_opcodes,
                    descriptor_data,
                    emit_markers,
                )?
                .dispatch;
                emitted.push((fn_index, prepared, dispatch));
            }

            for (fn_index, prepared, dispatch) in emitted {
                rewrite_as_wrapper(
                    module,
                    prepared.original,
                    WrapperRuntime::Call { dispatch },
                    fn_index,
                    descriptor_seed,
                    &prepared.signature,
                    profile.abi.integer_returns.len(),
                    emit_markers,
                )?;
            }
        },
        RuntimeEntry::Inline => {
            let shared_helpers = profile.runtime.scope == RuntimeScope::Module;
            for (fn_index, prepared) in prepared.into_iter().enumerate() {
                let helper_suffix = if shared_helpers {
                    group_suffix.as_str()
                } else {
                    prepared.safe_name.as_str()
                };
                let handler_salt = if uses_shared_module_runtime(&profile) {
                    "module"
                } else {
                    prepared.safe_name.as_str()
                };
                let helpers = runtime::emit_runtime_helpers(module, &profile, helper_suffix, emit_markers)?;
                rewrite_as_wrapper(
                    module,
                    prepared.original,
                    WrapperRuntime::Inline {
                        profile: &profile,
                        helpers,
                        handler_salt,
                        used_opcodes: &prepared.bytecode.used_opcodes,
                        descriptor_data,
                    },
                    fn_index,
                    descriptor_seed,
                    &prepared.signature,
                    profile.abi.integer_returns.len(),
                    emit_markers,
                )?;
            }
        },
    }

    Ok(())
}

fn uses_shared_module_runtime(profile: &ProfilePackage) -> bool {
    profile.runtime.scope == RuntimeScope::Module
        && profile.runtime.enhancements.handler_clone == amice_vm::runtime::HandlerClonePolicy::Disabled
}

fn ensure_abi_covers_signature(
    profile: &ProfilePackage,
    signature: &translator::FunctionSignature,
) -> anyhow::Result<()> {
    if signature.param_widths.len() > profile.abi.integer_args.len() {
        anyhow::bail!(
            "profile ABI maps {} integer/pointer arguments but function needs {}",
            profile.abi.integer_args.len(),
            signature.param_widths.len()
        );
    }
    let needed_returns = signature.return_slot_count();
    if needed_returns > 0 && profile.abi.integer_returns.is_empty() {
        anyhow::bail!("profile ABI does not define ret0 for a non-void function");
    }
    if needed_returns > profile.abi.integer_returns.len() {
        anyhow::bail!(
            "profile ABI maps {} return values but function needs {}",
            profile.abi.integer_returns.len(),
            needed_returns
        );
    }
    Ok(())
}

fn load_profile(cfg: &VmVirtualizeConfig) -> anyhow::Result<ProfilePackage> {
    let profile = match &cfg.profile_path {
        Some(path) => ProfilePackage::load_from_path(Path::new(path))?,
        None => ProfilePackage::builtin_test()?,
    };
    Ok(profile)
}

fn emit_bytecode_global<'ctx>(
    module: &mut Module<'ctx>,
    safe_name: &str,
    bytecode: &BytecodeImage,
    emit_markers: bool,
) -> anyhow::Result<GlobalValue<'ctx>> {
    // bytecode 作为 private constant global 进入 IR，并加入 compiler.used，避免后续优化把只有
    // runtime 间接引用的数据删掉。
    let ctx = module.get_context();
    let i8_type = ctx.i8_type();
    let values = bytecode
        .bytes
        .iter()
        .map(|byte| i8_type.const_int(*byte as u64, false))
        .collect::<Vec<_>>();
    let array = const_array(i8_type, &values);
    let name = if emit_markers {
        format!(".amice.vm.bytecode.{safe_name}")
    } else {
        private_symbol_name("bc", safe_name)
    };
    let global = module.add_global(i8_type.array_type(values.len() as u32), None, &name);
    global.set_initializer(&array);
    global.set_constant(true);
    global.set_linkage(Linkage::Private);
    module.append_to_compiler_used(global);
    /* 函数字节码是纯数据 → 可整体加密 */
    if let Some(sec) = vm_data_section(0) {
        global.set_section(Some(sec.as_str()));
    }
    Ok(global)
}

#[derive(Clone, Copy)]
struct BytecodeBlobPlacement {
    const_pool_offset: usize,
    code_offset: usize,
}

fn module_runtime_bytecode_blob(prepared: &[PreparedVirtualization<'_>]) -> (Vec<u8>, Vec<BytecodeBlobPlacement>) {
    // Runtime 只需要 const_pool 与 code segment。生产 blob 不保留 package header，避免 key/len/offset
    // 以第二份明文字段出现在 descriptor table 之外。
    let total_len = prepared
        .iter()
        .map(|item| item.bytecode.const_pool_len + item.bytecode.code_len)
        .sum();
    let mut bytes = Vec::with_capacity(total_len);
    let mut placements = Vec::with_capacity(prepared.len());
    let mut offset = 0;
    for item in prepared {
        let const_pool_start = item.bytecode.const_pool_offset;
        let const_pool_end = const_pool_start + item.bytecode.const_pool_len;
        let code_start = item.bytecode.code_offset;
        let code_end = code_start + item.bytecode.code_len;
        let const_pool_offset = offset;
        bytes.extend_from_slice(&item.bytecode.bytes[const_pool_start..const_pool_end]);
        offset += item.bytecode.const_pool_len;
        let code_offset = offset;
        bytes.extend_from_slice(&item.bytecode.bytes[code_start..code_end]);
        offset += item.bytecode.code_len;
        placements.push(BytecodeBlobPlacement {
            const_pool_offset,
            code_offset,
        });
    }
    (bytes, placements)
}

/* 2026-11-12 实验：验证 set_section 行为。
 *
 * 目的是区分两件事：
 *   A. 段名换成 .ncr/.nct（非标准段名）导致崩溃
 *   B. 调用 set_section 这个动作本身导致崩溃
 *
 * 这次固定用 ".rodata"（与不调 set_section 时的落点相同），
 * 若真机正常 → 是段名问题（A）；若仍崩 → 是 set_section 本身（B）。 */
/* ── VM 的段归属（2026-11-13 重构，按用户架构对齐）─────────────────────
 *
 * 目标布局（用户明确要求）：
 *
 *   .ncx   业务代码被 VMP 后的【字节码 + wrapper】
 *          由锁箱加密 —— 这才是锁箱要锁的东西
 *   .ncr   第一套 VMP（nox 解密链）的【解释器】
 *          必须明文 —— 循环依赖：解 .ncx 的钥匙要执行 .ncr 里的代码
 *   .nct   第二套 VMP（消费方 sigcheck）的【解释器】
 *          可以加密 —— 那些函数在 constructor(65535) 才跑，解锁已完成
 *
 * 四个段的分工（2026-11-13 最终版）：
 *
 *   .ncx  业务代码 + VMP 壳     由业务代码自己的 section 属性决定，本文件不管
 *   .ncq  VM 字节码（纯数据）   AMICE_VM_DATA_SECTION 第 0 节
 *   .ncs  descriptor / native 表 AMICE_VM_DATA_SECTION 第 1 节（含重定位，必须明文）
 *   .ncr/ .nct  解释器          AMICE_VM_INSN_SECTION
 *
 * 为什么字节码和 descriptor 必须分开（clang 硬约束）：
 *   descriptor 表里有 R_AARCH64_RELATIVE 重定位，dlopen 时由链接器填真值；
 *   字节码是纯常量。若两者同段，加密时会把重定位槽一起覆盖 → 垃圾指针。
 *   2026-11-12 实测：.ncr 内 83 个 RELATIVE 全落在 descriptor 区间。
 *
 * 为什么不能把字节码放进 .ncx（clang 硬约束）：
 *   .ncx 里有函数（AX），const 数据进同名字段报
 *   `error: 'f' causes a section type conflict with 'tbl'`（实测确认）。
 *
 * ⚠️⚠️ 2026-11-13 历史修正：此前（cef1b02 / a635746 / ae6d415）我用
 *    AMICE_VM_DATA_SECTION / AMICE_VM_PTR_SECTION 把【字节码和
 *    descriptor 表】搬进 .ncr/.nct —— 那两个段名后来改作解释器用了，
 *    语义冲突。现在数据段与解释器段彻底分开，各有自己的环境变量。
 *
 *    实测证据（2026-11-13，按旧方案编出来的产物）：
 *      .ncx  39,116 B  只有 wrapper，没有字节码
 *      .nct 128,533 B  是字节码数据（反汇编全是 invalid，不是代码）
 *      .text 里的 8 个解释器（stp x29,x30,[sp,#-0x60]! 开头）没被锁箱
 *    与设计意图正好相反：锁箱锁了壳，真逻辑（解释器 + 字节码）都在外面。
 *
 *    现在改为：
 *      · 删掉字节码 / descriptor 表的 set_section → 回到链接器默认落点
 *        （跟着函数走，落在 .ncx / .text 旁边）
 *      · 新增 AMICE_VM_INSN_SECTION，只作用于【独立成形的解释器函数】
 *        （runtime.rs 的 add_private_runtime_function，Normal 策略那个）
 *
 * ⚠️ 解释器段必须【可执行】（SHF_EXECINSTR）。它是代码，放进只读数据段
 *    执行即 SIGSEGV。构建脚本要把段名指到 AX 段上。
 * ⚠️ 段名不带 vm/vmp/amice 字样：段名留在 .shstrtab（strip 删不掉），
 *    自解释的名字等于告诉逆向者"这里是 VM"。
 */
const VM_INSN_SECTION_ENV: &str = "AMICE_VM_INSN_SECTION";
/* 数据段：字节码 / descriptor 表 / native 表 / 元数据。
 *
 * 为什么要与解释器段分开（硬约束，不能合并）：
 *   clang 拒绝同名的段里既有函数又有 const 数据 ——
 *       error: 'f' causes a section type conflict with 'tbl'
 *   实测确认（2026-11-13）。解释器是代码要 AX，字节码是数据要 A，
 *   同名即冲突。所以两类必须两个段名。
 *
 * 支持逗号分隔的多段名（与 --section 风格一致）：
 *   AMICE_VM_DATA_SECTION=".ncq,.ncs"
 *   → 字节码进 .ncq，descriptor/native 表进 .ncs
 *   （因为后者含 R_AARCH64_RELATIVE 重定位，加密会覆盖链接器填的指针）*/
const VM_DATA_SECTION_ENV: &str = "AMICE_VM_DATA_SECTION";

/// 读环境变量指定段名；空 / 非法（非 '.' 开头）时返回 None
/// —— None 表示【不调用 set_section】，保持上游行为（链接器默认落点）。
fn vm_section_from_env(var: &str) -> Option<String> {
    match std::env::var(var) {
        Ok(v) if !v.trim().is_empty() => {
            let name = v.trim().to_string();
            if !name.starts_with('.') {
                log::warn!("{var}={name:?} 不以 '.' 开头，忽略（不设段）");
                None
            } else {
                Some(name)
            }
        },
        _ => None,
    }
}

/// 解释器（dispatch）落哪个段。未配置时返回 None → 不调用 set_section。
pub(crate) fn vm_insn_section() -> Option<String> {
    vm_section_from_env(VM_INSN_SECTION_ENV)
}

/// 数据 global 落哪个段。支持按位置取（`idx=0` 是第一节）。
/// 未配置 / 段数不够时返回 None → 不设段（保持上游默认落点）。
pub(crate) fn vm_data_section(idx: usize) -> Option<String> {
    let raw = std::env::var(VM_DATA_SECTION_ENV).ok()?;
    let name = raw.split(',').map(str::trim).filter(|x| !x.is_empty()).nth(idx)?;
    if !name.starts_with('.') {
        log::warn!("{VM_DATA_SECTION_ENV} 第 {} 节 {name:?} 不以 '.' 开头，忽略", idx + 1);
        return None;
    }
    Some(name.to_string())
}

fn emit_runtime_bytecode_global<'ctx>(
    module: &mut Module<'ctx>,
    group_suffix: &str,
    bytes: &[u8],
    emit_markers: bool,
) -> anyhow::Result<GlobalValue<'ctx>> {
    let ctx = module.get_context();
    let i8_type = ctx.i8_type();
    let values = bytes
        .iter()
        .map(|byte| i8_type.const_int(*byte as u64, false))
        .collect::<Vec<_>>();
    let array = const_array(i8_type, &values);
    let name = if emit_markers {
        format!(".amice.vm.bytecode.module.{group_suffix}")
    } else {
        private_symbol_name("bcm", group_suffix)
    };
    let global = module.add_global(i8_type.array_type(values.len() as u32), None, &name);
    global.set_initializer(&array);
    global.set_constant(true);
    global.set_linkage(Linkage::Private);
    module.append_to_compiler_used(global);
    /* 模块字节码是纯数据 → 与函数字节码同段 */
    if let Some(sec) = vm_data_section(0) {
        global.set_section(Some(sec.as_str()));
    }
    Ok(global)
}

fn module_native_bases(prepared: &[PreparedVirtualization<'_>]) -> Vec<usize> {
    let mut next_base = 0;
    prepared
        .iter()
        .map(|item| {
            let base = next_base;
            next_base += item.native_calls.len();
            base
        })
        .collect()
}

fn emit_marker_global<'ctx>(module: &mut Module<'ctx>, safe_name: &str) -> anyhow::Result<GlobalValue<'ctx>> {
    let ctx = module.get_context();
    let i8_type = ctx.i8_type();
    let marker = b"AMICE_VMP_RUNTIME_BYTECODE\0";
    let values = marker
        .iter()
        .map(|byte| i8_type.const_int(*byte as u64, false))
        .collect::<Vec<_>>();
    let array = const_array(i8_type, &values);
    let global = module.add_global(
        i8_type.array_type(values.len() as u32),
        None,
        &format!(".amice.vm.meta.{safe_name}"),
    );
    global.set_initializer(&array);
    global.set_constant(true);
    global.set_linkage(Linkage::Private);
    module.append_to_compiler_used(global);
    /* 元数据是纯数据 → 与字节码同段 */
    if let Some(sec) = vm_data_section(0) {
        global.set_section(Some(sec.as_str()));
    }
    Ok(global)
}

fn emit_module_native_call_table<'ctx>(
    module: &mut Module<'ctx>,
    group_suffix: &str,
    prepared: &[PreparedVirtualization<'ctx>],
    emit_markers: bool,
) -> anyhow::Result<GlobalValue<'ctx>> {
    // runtime 只知道固定 i64 调用 ABI。这里为每个真实 LLVM callee 建一个 thunk，
    // 再把所有函数的 thunk 指针放进同一张表。descriptor 负责给每个函数记录 base/count。
    let ctx = module.get_context();
    let i8_type = ctx.i8_type();
    let ptr_type = ptr_type!(ctx, i8_type);
    let _ = i8_type;
    let mut values = Vec::new();
    for item in prepared {
        for (index, target) in item.native_calls.iter().enumerate() {
            let thunk = emit_native_call_thunk(module, &item.safe_name, index, target, emit_markers)?;
            values.push(thunk.as_global_value().as_pointer_value());
        }
    }
    if values.is_empty() {
        values.push(ptr_type.const_null());
    }

    let array = const_array(ptr_type, &values);
    let name = if emit_markers {
        format!(".amice.vm.native_table.module.{group_suffix}")
    } else {
        private_symbol_name("nt", group_suffix)
    };
    let global = module.add_global(ptr_type.array_type(values.len() as u32), None, &name);
    global.set_initializer(&array);
    global.set_constant(true);
    global.set_linkage(Linkage::Private);
    module.append_to_compiler_used(global);
    /* native 表是指针数组（含重定位）→ 与 descriptor 同段 */
    if let Some(sec) = vm_data_section(1) {
        global.set_section(Some(sec.as_str()));
    }
    Ok(global)
}

fn emit_descriptor_table<'ctx>(
    module: &mut Module<'ctx>,
    group_suffix: &str,
    prepared: &[PreparedVirtualization<'ctx>],
    bytecode_placements: &[BytecodeBlobPlacement],
    native_bases: &[usize],
    seed: u64,
    emit_markers: bool,
) -> anyhow::Result<GlobalValue<'ctx>> {
    let ctx = module.get_context();
    let i64_type = ctx.i64_type();
    let mut values = Vec::with_capacity(prepared.len() * runtime::DESCRIPTOR_FIELD_COUNT);
    for (fn_index, ((item, placement), native_base)) in prepared
        .iter()
        .zip(bytecode_placements.iter())
        .zip(native_bases.iter())
        .enumerate()
    {
        let fields = [
            placement.code_offset as u64,
            item.bytecode.code_len as u64,
            placement.const_pool_offset as u64,
            item.bytecode.const_pool_len as u64,
            item.bytecode.key,
            *native_base as u64,
            item.native_calls.len() as u64,
            runtime::descriptor_guard(seed, fn_index),
        ];
        for (field_index, plain) in fields.into_iter().enumerate() {
            values.push(i64_type.const_int(
                runtime::encrypt_descriptor_field(seed, fn_index, field_index, plain),
                false,
            ));
        }
    }
    let array = const_array(i64_type, &values);
    let name = if emit_markers {
        format!(".amice.vm.descriptor_table.{group_suffix}")
    } else {
        private_symbol_name("dt", group_suffix)
    };
    let global = module.add_global(i64_type.array_type(values.len() as u32), None, &name);
    global.set_initializer(&array);
    global.set_constant(true);
    global.set_linkage(Linkage::Private);
    module.append_to_compiler_used(global);
    /* descriptor 表含 R_AARCH64_RELATIVE 重定位 → 必须明文，单独段 */
    if let Some(sec) = vm_data_section(1) {
        global.set_section(Some(sec.as_str()));
    }
    Ok(global)
}

fn emit_native_call_thunk<'ctx>(
    module: &mut Module<'ctx>,
    safe_name: &str,
    index: usize,
    target: &translator::NativeCallTarget<'ctx>,
    emit_markers: bool,
) -> anyhow::Result<FunctionValue<'ctx>> {
    let ctx = module.get_context();
    let i64_type = ctx.i64_type();
    let thunk_arg_types = (0..NATIVE_CALL_MAX_ARGS).map(|_| i64_type.into()).collect::<Vec<_>>();
    let thunk_ret_type = ctx.struct_type(&vec![i64_type.into(); NATIVE_CALL_MAX_RETURNS], false);
    let thunk_type = thunk_ret_type.fn_type(&thunk_arg_types, false);
    let name = if emit_markers {
        format!(".amice.vm.native_thunk.{safe_name}.{index}")
    } else {
        private_symbol_name("nth", &format!("{safe_name}.{index}"))
    };
    let thunk = module.add_function(&name, thunk_type, Some(Linkage::Private));
    thunk.as_global_value().set_unnamed_address(UnnamedAddress::Global);
    let entry = ctx.append_basic_block(thunk, "entry");
    let builder = ctx.create_builder();
    builder.position_at_end(entry);

    let args = rebuild_native_thunk_args(&builder, thunk, target)?;

    let call = builder.build_call(target.function, &args, "amice.vm.native.target")?;
    copy_function_attributes_to_call_site(call, target.function);
    let mut ret_tuple = thunk_ret_type.get_undef();
    if !target.returns_void {
        let ret = call
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| anyhow::anyhow!("native thunk target should return a value"))?;
        let returns = if matches!(
            ret.get_type(),
            BasicTypeEnum::StructType(_) | BasicTypeEnum::ArrayType(_) | BasicTypeEnum::VectorType(_)
        ) {
            collect_native_aggregate_return_values(&builder, i64_type, ret, &target.return_fields)?
        } else if target.return_fields.len() == 1 {
            vec![native_return_to_i64(&builder, i64_type, ret, target.return_fields[0])?]
        } else {
            anyhow::bail!("native thunk has multiple return slots but callee did not return an aggregate");
        };
        for (index, value) in returns.into_iter().take(NATIVE_CALL_MAX_RETURNS).enumerate() {
            ret_tuple = builder
                .build_insert_value(ret_tuple, value, index as u32, "amice.vm.native.ret.slot")?
                .into_struct_value();
        }
    }
    builder.build_return(Some(&ret_tuple))?;
    module.append_to_compiler_used(thunk.as_global_value());
    Ok(thunk)
}

enum WrapperRuntime<'ctx, 'profile> {
    Call {
        dispatch: FunctionValue<'ctx>,
    },
    Inline {
        profile: &'profile ProfilePackage,
        helpers: runtime::RuntimeHelpers<'ctx>,
        handler_salt: &'profile str,
        used_opcodes: &'profile BTreeSet<amice_vm::isa::Opcode>,
        descriptor_data: runtime::DescriptorRuntimeData<'ctx>,
    },
}

fn rewrite_as_wrapper<'ctx>(
    module: &mut Module<'ctx>,
    original: FunctionValue<'ctx>,
    wrapper_runtime: WrapperRuntime<'ctx, '_>,
    fn_index: usize,
    descriptor_seed: u64,
    signature: &translator::FunctionSignature,
    abi_return_count: usize,
    emit_markers: bool,
) -> anyhow::Result<()> {
    // 改写策略是“原函数临时改名 + 新建同名 wrapper”。这样外部符号、调用约定和属性仍挂在
    // 原名称上；wrapper 构建完成后会删除临时原函数体，避免在产物里留下明文逻辑。
    let ctx = module.get_context();
    let i64_type = ctx.i64_type();
    let fn_type = original.get_type();
    let original_linkage = original.get_linkage();
    let original_name = original.get_name().to_string_lossy().into_owned();
    let preserved_name = if emit_markers {
        format!(".amice.vm.original.{}", safe_symbol_suffix(&original_name))
    } else {
        private_symbol_name("orig", &original_name)
    };
    set_function_name(original, &preserved_name);
    original.set_linkage(Linkage::Private);
    original.as_global_value().set_unnamed_address(UnnamedAddress::Global);

    // 原始函数体只在 wrapper 生成期间作为属性和 direct-call retarget 的锚点保留。
    // 最终会把 annotation metadata 等剩余 use 指向 wrapper，再删除这个 private body。
    let wrapper = module.add_function(&original_name, fn_type, Some(original_linkage));
    copy_function_attributes(wrapper, original);
    // 继承原函数的【段归属】：否则原本住在自定义 section 里的函数会被搬到
    // 默认的 .text，破坏依赖段名的加密方案。
    //
    // 为什么需要（本项目实测）：nox 的锁箱（so-section-lock.py）是按段加密的
    // ——只把名字叫 .ncx 的那一段整段锁成密文。函数一旦被 VMP 换成新 wrapper
    // 又丢了 section 属性，就会落到 .text 明文段：锁箱照常工作，但对象不在里面了。
    // 净效果是「抗内存 dump ↑ 但磁盘明文暴露 ↑」，等于拿一个保护换另一个。
    //
    // 实测证据（真机产物 libnc.so，v0.1.6-beta.1）：
    //   nc_mix64 等 5 个函数 VMP 成功，但 .ncx 反而从 40,188 降到 39,444 B，
    //   而 .text 涨 22KB —— 函数被搬出去了。
    //
    // section 在 LLVM 里不是 function attribute（那是 copy_function_attributes
    // 负责的 AttributeLoc::Function），而是 GlobalObject 的独立字段，
    // 必须单独 get/set —— 这就是上游漏掉这一行的原因。
    //
    // API 形态（inkwell 0.11）：FunctionValue::get_section() -> Option<&CStr>
    //                          FunctionValue::set_section(Option<&str>)
    // CStr → &str 用 to_str()（固有方法，不需要 CStr 在作用域内）。
    // set_section 是 consuming self，但 FunctionValue 是 Copy，wrapper 之后仍可用。
    if let Some(section) = original.get_section() {
        if let Some(name) = section.to_str().ok() {
            wrapper.set_section(Some(name));
        }
    }
    wrapper.clear_stale_analysis_attrs_after_cfg_rewrite();

    let entry = ctx.append_basic_block(wrapper, "entry");
    let builder = ctx.create_builder();
    builder.position_at_end(entry);

    let ret_slot_count = signature.return_slot_count().max(abi_return_count).max(1);
    let ret_slots_type = i64_type.array_type(ret_slot_count as u32);
    let ret_slots = builder.build_alloca(ret_slots_type, "amice.vm.ret.slots")?;

    // dispatcher ABI 固定为：opaque fn_token、return slots、host argument slots。
    // wrapper 负责把原函数的整数和指针参数扩展或转换成 i64，再在返回时还原成原 LLVM 类型。
    let fn_token = build_obfuscated_fn_token(&builder, i64_type, fn_index, descriptor_seed)?;

    let arg_slots_type = i64_type.array_type(HOST_VM_MAX_ARGS as u32);
    let arg_slots = builder.build_alloca(arg_slots_type, "amice.vm.arg.slots")?;
    let flattened_params = flattened_wrapper_params(&builder, i64_type, wrapper, signature)?;
    for index in 0..HOST_VM_MAX_ARGS {
        let value = flattened_params
            .get(index)
            .copied()
            .unwrap_or_else(|| i64_type.const_zero());
        let slot = builder.build_gep2(
            arg_slots_type,
            arg_slots,
            &[i64_type.const_zero(), i64_type.const_int(index as u64, false)],
            "amice.vm.arg.slot",
        )?;
        builder.build_store(slot, value)?;
    }

    let ret64 = match wrapper_runtime {
        WrapperRuntime::Call { dispatch } => {
            let args = [
                BasicMetadataValueEnum::from(fn_token),
                BasicMetadataValueEnum::from(ret_slots),
                BasicMetadataValueEnum::from(arg_slots),
            ];
            let call = builder.build_call(dispatch, &args, "amice.vm.ret")?;
            call.try_as_basic_value()
                .basic()
                .ok_or_else(|| anyhow::anyhow!("dispatch should return i64"))?
                .into_int_value()
        },
        WrapperRuntime::Inline {
            profile,
            helpers,
            handler_salt,
            used_opcodes,
            descriptor_data,
        } => {
            let ret_value_slot = builder.build_alloca(i64_type, "amice.vm.ret.value")?;
            let after_vm = ctx.append_basic_block(wrapper, "after_vm");
            runtime::emit_inline_dispatch_cfg(
                module,
                profile,
                helpers,
                runtime::InlineDispatchParams {
                    function: wrapper,
                    start_block: entry,
                    fn_token,
                    ret_slots,
                    arg_slots,
                    ret_value_slot,
                    after_vm,
                    handler_salt,
                    used_opcodes,
                    descriptor_data,
                },
            )?;
            builder.position_at_end(after_vm);
            builder
                .build_load2(i64_type, ret_value_slot, "amice.vm.ret")?
                .into_int_value()
        },
    };

    if signature.returns_void {
        // void 函数仍需要执行 dispatcher，因为副作用已经被 VM bytecode 表达；只是 wrapper
        // 不从返回寄存器取值。
        builder.build_return(None)?;
        finalize_virtualized_original(module, original, wrapper);
        return Ok(());
    }

    let return_type = fn_type
        .get_return_type()
        .ok_or_else(|| anyhow::anyhow!("wrapper return type unexpectedly void"))?;
    if signature.has_aggregate_return() {
        // 多字段 aggregate return 通过 ret_slots 返回。dispatcher 的 i64 返回值只保留标量快捷路径，
        // struct/array 字段需要逐槽重建回原 LLVM aggregate。
        let ret = rebuild_aggregate_return(&builder, i64_type, ret_slots_type, ret_slots, return_type, signature)?;
        builder.build_return(Some(&ret))?;
        finalize_virtualized_original(module, original, wrapper);
        return Ok(());
    }

    if signature.return_is_pointer {
        let ret = builder.build_int_to_ptr(ret64, return_type.into_pointer_type(), "amice.vm.ret.ptr")?;
        builder.build_return(Some(&ret))?;
    } else if signature.return_is_float {
        let ret = return_float_from_i64_bits(&builder, ret64, return_type)?;
        builder.build_return(Some(&ret))?;
    } else {
        let return_type = return_type.into_int_type();
        let ret = if signature.return_width == 64 {
            ret64
        } else {
            builder.build_int_truncate(ret64, return_type, "amice.vm.ret.trunc")?
        };
        builder.build_return(Some(&ret))?;
    }

    finalize_virtualized_original(module, original, wrapper);

    Ok(())
}

fn build_obfuscated_fn_token<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    fn_index: usize,
    descriptor_seed: u64,
) -> anyhow::Result<amice_plugin::inkwell::values::IntValue<'ctx>> {
    let token = runtime::obfuscated_fn_token(descriptor_seed, fn_index);
    let split_a = runtime::splitmix64(descriptor_seed ^ ((fn_index as u64) << 1) ^ 0x2b99_2ddf_a232_49d6);
    let split_b = token.rotate_right(13).wrapping_sub(split_a);
    let parts_type = i64_type.array_type(2);
    let parts = builder.build_alloca(parts_type, "amice.vm.fn.token.parts")?;
    for (index, value) in [split_a, split_b].into_iter().enumerate() {
        let slot = builder.build_gep2(
            parts_type,
            parts,
            &[i64_type.const_zero(), i64_type.const_int(index as u64, false)],
            "amice.vm.fn.token.part.ptr",
        )?;
        builder.build_store(slot, i64_type.const_int(value, false))?;
    }
    let first = load_token_part(builder, i64_type, parts_type, parts, 0)?;
    let second = load_token_part(builder, i64_type, parts_type, parts, 1)?;
    let mixed = builder.build_int_add(first, second, "amice.vm.fn.token.mix")?;
    rotate_left_i64_const(builder, i64_type, mixed, 13, "amice.vm.fn.token")
}

fn load_token_part<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    parts_type: amice_plugin::inkwell::types::ArrayType<'ctx>,
    parts: amice_plugin::inkwell::values::PointerValue<'ctx>,
    index: u64,
) -> anyhow::Result<amice_plugin::inkwell::values::IntValue<'ctx>> {
    let ptr = builder.build_gep2(
        parts_type,
        parts,
        &[i64_type.const_zero(), i64_type.const_int(index, false)],
        "amice.vm.fn.token.part.load.ptr",
    )?;
    Ok(builder
        .build_load2(i64_type, ptr, "amice.vm.fn.token.part")?
        .into_int_value())
}

fn rotate_left_i64_const<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    value: amice_plugin::inkwell::values::IntValue<'ctx>,
    amount: u64,
    name: &str,
) -> anyhow::Result<amice_plugin::inkwell::values::IntValue<'ctx>> {
    let amount = amount & 63;
    if amount == 0 {
        return Ok(value);
    }
    let left = builder.build_left_shift(value, i64_type.const_int(amount, false), &format!("{name}.left"))?;
    let right = builder.build_right_shift(
        value,
        i64_type.const_int(64 - amount, false),
        false,
        &format!("{name}.right"),
    )?;
    Ok(builder.build_or(left, right, name)?)
}

fn finalize_virtualized_original<'ctx>(
    module: &Module<'ctx>,
    original: FunctionValue<'ctx>,
    wrapper: FunctionValue<'ctx>,
) {
    redirect_direct_calls_to_wrapper(module, original, wrapper);
    original.replace_all_uses_with(wrapper);
    // SAFETY: `has_unsupported_function_uses` 已经保证原函数地址不会被非 direct-call 或
    // annotation metadata 泄露。上面先把 direct-call 和剩余 metadata use 都改到 wrapper，
    // 删除 private original 不会留下悬挂引用。
    unsafe {
        original.delete();
    }
}

fn copy_function_attributes<'ctx>(target: FunctionValue<'ctx>, source: FunctionValue<'ctx>) {
    target.set_call_conventions(source.get_call_conventions());
    copy_function_attributes_at(target, source, AttributeLoc::Function);
    copy_function_attributes_at(target, source, AttributeLoc::Return);

    for index in 0..source.count_params() {
        copy_function_attributes_at(target, source, AttributeLoc::Param(index));
    }
}

fn copy_function_attributes_at<'ctx>(target: FunctionValue<'ctx>, source: FunctionValue<'ctx>, loc: AttributeLoc) {
    for attr in source.attributes(loc) {
        add_function_attribute_if_missing(target, loc, attr);
    }
}

fn add_function_attribute_if_missing(function: FunctionValue<'_>, loc: AttributeLoc, attr: Attribute) {
    if !function.attributes(loc).contains(&attr) {
        function.add_attribute(loc, attr);
    }
}

fn copy_function_attributes_to_call_site(call: CallSiteValue<'_>, source: FunctionValue<'_>) {
    call.set_call_convention(source.get_call_conventions());
    copy_function_attributes_to_call_site_at(call, source, AttributeLoc::Return);

    for index in 0..source.count_params() {
        copy_function_attributes_to_call_site_at(call, source, AttributeLoc::Param(index));
    }
}

fn copy_function_attributes_to_call_site_at(call: CallSiteValue<'_>, source: FunctionValue<'_>, loc: AttributeLoc) {
    for attr in source.attributes(loc) {
        add_call_site_attribute_if_missing(call, loc, attr);
    }
}

fn add_call_site_attribute_if_missing(call: CallSiteValue<'_>, loc: AttributeLoc, attr: Attribute) {
    if !call.attributes(loc).contains(&attr) {
        call.add_attribute(loc, attr);
    }
}

fn rebuild_aggregate_return<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    ret_slots_type: amice_plugin::inkwell::types::ArrayType<'ctx>,
    ret_slots: amice_plugin::inkwell::values::PointerValue<'ctx>,
    return_type: BasicTypeEnum<'ctx>,
    signature: &translator::FunctionSignature,
) -> anyhow::Result<BasicValueEnum<'ctx>> {
    if !matches!(
        return_type,
        BasicTypeEnum::StructType(_) | BasicTypeEnum::ArrayType(_) | BasicTypeEnum::VectorType(_)
    ) {
        anyhow::bail!("aggregate signature return type is not a struct, array, or fixed vector");
    }
    let mut slot_index = 0;
    let value = rebuild_aggregate_return_value(
        builder,
        i64_type,
        ret_slots_type,
        ret_slots,
        return_type,
        &mut slot_index,
    )?;
    if slot_index != signature.aggregate_return_fields.len() {
        anyhow::bail!(
            "aggregate return field count mismatch: signature has {}, wrapper rebuilt {}",
            signature.aggregate_return_fields.len(),
            slot_index
        );
    }
    Ok(value)
}

fn rebuild_aggregate_return_value<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    ret_slots_type: amice_plugin::inkwell::types::ArrayType<'ctx>,
    ret_slots: amice_plugin::inkwell::values::PointerValue<'ctx>,
    return_type: BasicTypeEnum<'ctx>,
    slot_index: &mut usize,
) -> anyhow::Result<BasicValueEnum<'ctx>> {
    match return_type {
        BasicTypeEnum::StructType(struct_type) => {
            let mut aggregate = struct_type.get_undef();
            for index in 0..struct_type.count_fields() {
                let field_type = struct_type
                    .get_field_type_at_index(index)
                    .ok_or_else(|| anyhow::anyhow!("aggregate return struct field {index} is unavailable"))?;
                let field = rebuild_aggregate_return_value(
                    builder,
                    i64_type,
                    ret_slots_type,
                    ret_slots,
                    field_type,
                    slot_index,
                )
                .with_context(|| format!("aggregate return struct field {index}"))?;
                aggregate = builder
                    .build_insert_value(aggregate, field, index, "amice.vm.ret.field")?
                    .into_struct_value();
            }
            Ok(aggregate.into())
        },
        BasicTypeEnum::ArrayType(array_type) => {
            let mut aggregate = array_type.get_undef();
            let element_type = array_type.get_element_type();
            for index in 0..array_type.len() {
                let element = rebuild_aggregate_return_value(
                    builder,
                    i64_type,
                    ret_slots_type,
                    ret_slots,
                    element_type,
                    slot_index,
                )
                .with_context(|| format!("aggregate return array element {index}"))?;
                aggregate = builder
                    .build_insert_value(aggregate, element, index, "amice.vm.ret.element")?
                    .into_array_value();
            }
            Ok(aggregate.into())
        },
        BasicTypeEnum::VectorType(vector_type) => {
            let mut vector = vector_type.get_undef();
            let index_type = i64_type.get_context().i32_type();
            let element_type = vector_type.get_element_type();
            for index in 0..vector_type.get_size() {
                let element = rebuild_aggregate_return_value(
                    builder,
                    i64_type,
                    ret_slots_type,
                    ret_slots,
                    element_type,
                    slot_index,
                )
                .with_context(|| format!("aggregate return vector lane {index}"))?;
                vector = builder.build_insert_element(
                    vector,
                    element,
                    index_type.const_int(u64::from(index), false),
                    "amice.vm.ret.lane",
                )?;
            }
            Ok(vector.into())
        },
        scalar_type => {
            let zero = i64_type.const_zero();
            let slot = *slot_index;
            *slot_index += 1;
            let slot_ptr = builder.build_in_bounds_gep2(
                ret_slots_type,
                ret_slots,
                &[zero, i64_type.const_int(slot as u64, false)],
                "amice.vm.ret.slot.ptr",
            )?;
            let raw = builder
                .build_load2(i64_type, slot_ptr, "amice.vm.ret.slot.raw")?
                .into_int_value();
            return_slot_to_value(builder, raw, scalar_type)
        },
    }
}

fn redirect_direct_calls_to_wrapper<'ctx>(
    module: &Module<'ctx>,
    original: FunctionValue<'ctx>,
    wrapper: FunctionValue<'ctx>,
) {
    for function in module.get_functions() {
        for block in function.get_basic_blocks() {
            for instruction in block.get_instructions() {
                if !is_direct_call_to(instruction.as_value_ref(), original.as_value_ref()) {
                    continue;
                }

                let callee_operand_index = instruction.get_num_operands().saturating_sub(1);
                // SAFETY: LLVM 把 direct callee 存在最后一个 call operand 中。`wrapper` 拥有和
                // 原函数完全相同的类型，因此只替换这个 operand 可以保持 call-site 类型正确，同时避免
                // module-wide RAUW 连 metadata annotation 一起改写。
                unsafe {
                    LLVMSetOperand(instruction.as_value_ref(), callee_operand_index, wrapper.as_value_ref());
                }
            }
        }
    }
}

fn has_unsupported_function_uses(function: FunctionValue<'_>) -> bool {
    // SAFETY: pass 正在 LLVM 内运行，`function` 和所有 user 都是 live 的。
    // 这里仅检查 use list 和 value name，不改变所有权。
    unsafe {
        let original = function.as_value_ref();
        let mut use_ref = LLVMGetFirstUse(original);
        while !use_ref.is_null() {
            let user = LLVMGetUser(use_ref);
            if !is_direct_call_to(user, original) && !reaches_allowed_aggregate(user, 4) {
                return true;
            }
            use_ref = LLVMGetNextUse(use_ref);
        }
    }
    false
}

/// 允许的聚合引用：`@llvm.global.annotations` 与 `@llvm.used`。
///
/// ⚠️ 2026-11-11（本 fork 新增 `@llvm.used`）：上游只豁免 annotations，
/// 把 `@llvm.used` 也判成 non-call address use 并跳过 VMP。
///
/// 但 `@llvm.used` 的语义是【别删除这个符号】，不是【取地址去用】。
/// clang 在 `__attribute__((used))` / `retain` 时生成这张表，
/// 目的恰恰是防 `--gc-sections` 回收 —— 与 VMP 完全不冲突。
///
/// 实测后果（不豁免时）：项目为了让 VMP 通过，只能删掉 `used`/`retain`，
/// 结果函数被 `--gc-sections` 边缘化成死代码，`.ncx` 里留下的是没人调用的
/// 副本，真正执行的是 `.text` 里的另一份 —— 「VMP 报成功但加密段没变化」。
///
/// 豁免它之后，`used`/`retain` 可以保留（函数不会被 gc），VMP 也能处理它们。
fn reaches_allowed_aggregate(value: amice_plugin::inkwell::llvm_sys::prelude::LLVMValueRef, depth: u8) -> bool {
    // SAFETY: 这里递归遍历从函数 use 可达的 constant/global user。
    // 深度上限用于避免畸形 IR 中的病态环。
    unsafe {
        let name = value_name(value);
        if name == "llvm.global.annotations" || name == "llvm.used" {
            return true;
        }
        if depth == 0 {
            return false;
        }

        let mut use_ref = LLVMGetFirstUse(value);
        while !use_ref.is_null() {
            if reaches_allowed_aggregate(LLVMGetUser(use_ref), depth - 1) {
                return true;
            }
            use_ref = LLVMGetNextUse(use_ref);
        }
    }
    false
}

fn reaches_global_annotations(value: amice_plugin::inkwell::llvm_sys::prelude::LLVMValueRef, depth: u8) -> bool {
    // SAFETY: 这里递归遍历从函数 use 可达的 constant/global user。
    // 深度上限用于避免畸形 IR 中的病态环。
    unsafe {
        if value_name(value) == "llvm.global.annotations" {
            return true;
        }
        if depth == 0 {
            return false;
        }

        let mut use_ref = LLVMGetFirstUse(value);
        while !use_ref.is_null() {
            if reaches_global_annotations(LLVMGetUser(use_ref), depth - 1) {
                return true;
            }
            use_ref = LLVMGetNextUse(use_ref);
        }
    }
    false
}

fn is_direct_call_to(
    user: amice_plugin::inkwell::llvm_sys::prelude::LLVMValueRef,
    callee: amice_plugin::inkwell::llvm_sys::prelude::LLVMValueRef,
) -> bool {
    // SAFETY: `user` 是来自 use-list 或 instruction walk 的 LLVM value。
    // LLVM C API 会对非 call value 返回 null，因此探测是安全的。
    unsafe {
        if LLVMIsACallInst(user).is_null() {
            return false;
        }
        let operand_count = LLVMGetNumOperands(user);
        operand_count > 0 && LLVMGetOperand(user, (operand_count - 1) as u32) == callee
    }
}

fn value_name(value: amice_plugin::inkwell::llvm_sys::prelude::LLVMValueRef) -> String {
    // SAFETY: LLVM 在 `value` 生命周期内拥有返回指针；这里会立刻把字节复制到 owned Rust string。
    unsafe {
        let mut len = 0;
        let ptr = LLVMGetValueName2(value, &mut len);
        if ptr.is_null() {
            return String::new();
        }
        String::from_utf8_lossy(std::slice::from_raw_parts(ptr.cast::<u8>(), len)).into_owned()
    }
}

fn int_to_i64<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    value: amice_plugin::inkwell::values::IntValue<'ctx>,
) -> anyhow::Result<amice_plugin::inkwell::values::IntValue<'ctx>> {
    let width = value.get_type().get_bit_width();
    if width == 64 {
        Ok(value)
    } else {
        Ok(builder.build_int_z_extend(value, i64_type, "amice.vm.arg.zext")?)
    }
}

fn flattened_wrapper_params<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    wrapper: FunctionValue<'ctx>,
    signature: &translator::FunctionSignature,
) -> anyhow::Result<Vec<amice_plugin::inkwell::values::IntValue<'ctx>>> {
    let mut flattened = Vec::with_capacity(signature.param_widths.len());
    for (index, slots) in signature.params.iter().enumerate() {
        let param = wrapper
            .get_nth_param(index as u32)
            .ok_or_else(|| anyhow::anyhow!("missing wrapper parameter {index}"))?;
        match param.get_type() {
            BasicTypeEnum::StructType(_) | BasicTypeEnum::ArrayType(_) | BasicTypeEnum::VectorType(_) => {
                let mut field_index = 0;
                append_aggregate_wrapper_param(
                    builder,
                    i64_type,
                    param,
                    &slots.fields,
                    &mut field_index,
                    &mut flattened,
                )
                .with_context(|| format!("aggregate wrapper parameter {index}"))?;
                if field_index != slots.fields.len() {
                    anyhow::bail!(
                        "aggregate wrapper parameter {index} field count mismatch: signature has {}, flattened {}",
                        slots.fields.len(),
                        field_index
                    );
                }
            },
            _ => {
                let field = slots
                    .fields
                    .first()
                    .ok_or_else(|| anyhow::anyhow!("scalar wrapper parameter {index} has no field mapping"))?;
                if slots.fields.len() != 1 {
                    anyhow::bail!(
                        "scalar wrapper parameter {index} unexpectedly maps to {} fields",
                        slots.fields.len()
                    );
                }
                flattened.push(wrapper_param_leaf_to_i64(builder, i64_type, param, field)?);
            },
        }
    }
    if flattened.len() != signature.param_widths.len() {
        anyhow::bail!(
            "flattened wrapper parameter count mismatch: signature has {}, wrapper produced {}",
            signature.param_widths.len(),
            flattened.len()
        );
    }
    Ok(flattened)
}

fn append_aggregate_wrapper_param<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    value: BasicValueEnum<'ctx>,
    fields: &[translator::ReturnField],
    field_index: &mut usize,
    flattened: &mut Vec<amice_plugin::inkwell::values::IntValue<'ctx>>,
) -> anyhow::Result<()> {
    match value.get_type() {
        BasicTypeEnum::StructType(struct_type) => {
            let aggregate = value.into_struct_value();
            for index in 0..struct_type.count_fields() {
                let field = builder.build_extract_value(aggregate, index, "amice.vm.arg.field")?;
                append_aggregate_wrapper_param(builder, i64_type, field, fields, field_index, flattened)
                    .with_context(|| format!("aggregate wrapper struct field {index}"))?;
            }
            Ok(())
        },
        BasicTypeEnum::ArrayType(array_type) => {
            let aggregate = value.into_array_value();
            for index in 0..array_type.len() {
                let element = builder.build_extract_value(aggregate, index, "amice.vm.arg.element")?;
                append_aggregate_wrapper_param(builder, i64_type, element, fields, field_index, flattened)
                    .with_context(|| format!("aggregate wrapper array element {index}"))?;
            }
            Ok(())
        },
        BasicTypeEnum::VectorType(vector_type) => {
            let vector = value.into_vector_value();
            let index_type = i64_type.get_context().i32_type();
            for index in 0..vector_type.get_size() {
                let lane = builder.build_extract_element(
                    vector,
                    index_type.const_int(u64::from(index), false),
                    "amice.vm.arg.lane",
                )?;
                append_aggregate_wrapper_param(builder, i64_type, lane, fields, field_index, flattened)
                    .with_context(|| format!("aggregate wrapper vector lane {index}"))?;
            }
            Ok(())
        },
        _ => {
            let field = fields
                .get(*field_index)
                .ok_or_else(|| anyhow::anyhow!("aggregate wrapper parameter has more leaves than signature"))?;
            *field_index += 1;
            flattened.push(wrapper_param_leaf_to_i64(builder, i64_type, value, field)?);
            Ok(())
        },
    }
}

fn wrapper_param_leaf_to_i64<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    value: BasicValueEnum<'ctx>,
    field: &translator::ReturnField,
) -> anyhow::Result<amice_plugin::inkwell::values::IntValue<'ctx>> {
    match field.kind {
        translator::ScalarKind::Integer => int_to_i64(builder, i64_type, value.into_int_value()),
        translator::ScalarKind::Pointer => {
            Ok(builder.build_ptr_to_int(value.into_pointer_value(), i64_type, "amice.vm.arg.ptr")?)
        },
        translator::ScalarKind::Float => float_to_i64_bits(builder, i64_type, value),
    }
}

fn float_to_i64_bits<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    value: BasicValueEnum<'ctx>,
) -> anyhow::Result<amice_plugin::inkwell::values::IntValue<'ctx>> {
    let float = value.into_float_value();
    let width = translator::float_value_width(float)?;
    match width {
        16 => {
            let i16_type = i64_type.get_context().i16_type();
            let bits = builder
                .build_bit_cast(float, i16_type, "amice.vm.float.arg.bits16")?
                .into_int_value();
            Ok(builder.build_int_z_extend(bits, i64_type, "amice.vm.float.arg.bits64")?)
        },
        32 => {
            let i32_type = i64_type.get_context().i32_type();
            let bits = builder
                .build_bit_cast(float, i32_type, "amice.vm.float.arg.bits32")?
                .into_int_value();
            Ok(builder.build_int_z_extend(bits, i64_type, "amice.vm.float.arg.bits64")?)
        },
        64 => Ok(builder
            .build_bit_cast(float, i64_type, "amice.vm.float.arg.bits64")?
            .into_int_value()),
        _ => anyhow::bail!("unsupported float argument width {width}"),
    }
}

fn return_float_from_i64_bits<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    value: amice_plugin::inkwell::values::IntValue<'ctx>,
    target_type: BasicTypeEnum<'ctx>,
) -> anyhow::Result<BasicValueEnum<'ctx>> {
    let BasicTypeEnum::FloatType(float_type) = target_type else {
        anyhow::bail!("float signature return type is not a float");
    };
    Ok(float_from_i64_bits(builder, value, float_type)?.into())
}

fn float_from_i64_bits<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    value: amice_plugin::inkwell::values::IntValue<'ctx>,
    float_type: amice_plugin::inkwell::types::FloatType<'ctx>,
) -> anyhow::Result<amice_plugin::inkwell::values::FloatValue<'ctx>> {
    let width = translator::float_type_width(float_type.as_type_ref())?;
    match width {
        16 => {
            let i16_type = value.get_type().get_context().i16_type();
            let bits = builder.build_int_truncate(value, i16_type, "amice.vm.float.ret.bits16")?;
            Ok(builder
                .build_bit_cast(bits, float_type, "amice.vm.float.ret.f16")?
                .into_float_value())
        },
        32 => {
            let i32_type = value.get_type().get_context().i32_type();
            let bits = builder.build_int_truncate(value, i32_type, "amice.vm.float.ret.bits32")?;
            Ok(builder
                .build_bit_cast(bits, float_type, "amice.vm.float.ret.f32")?
                .into_float_value())
        },
        64 => Ok(builder
            .build_bit_cast(value, float_type, "amice.vm.float.ret.f64")?
            .into_float_value()),
        _ => anyhow::bail!("unsupported float return width {width}"),
    }
}

fn int_from_i64<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    value: amice_plugin::inkwell::values::IntValue<'ctx>,
    target_type: amice_plugin::inkwell::types::IntType<'ctx>,
) -> anyhow::Result<amice_plugin::inkwell::values::IntValue<'ctx>> {
    if target_type.get_bit_width() == 64 {
        Ok(value)
    } else {
        Ok(builder.build_int_truncate(value, target_type, "amice.vm.native.arg.trunc")?)
    }
}

fn rebuild_native_thunk_args<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    thunk: FunctionValue<'ctx>,
    target: &translator::NativeCallTarget<'ctx>,
) -> anyhow::Result<Vec<BasicMetadataValueEnum<'ctx>>> {
    if target.arg_types.len() != target.params.len() {
        anyhow::bail!(
            "native thunk parameter count mismatch: call site has {}, signature has {}",
            target.arg_types.len(),
            target.params.len()
        );
    }
    target
        .arg_types
        .iter()
        .copied()
        .zip(target.params.iter())
        .enumerate()
        .map(|(index, (ty, slots))| rebuild_native_thunk_arg(builder, thunk, ty, slots, index))
        .collect()
}

fn rebuild_native_thunk_arg<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    thunk: FunctionValue<'ctx>,
    ty: BasicMetadataTypeEnum<'ctx>,
    slots: &translator::FunctionParamSlots,
    arg_index: usize,
) -> anyhow::Result<BasicMetadataValueEnum<'ctx>> {
    match ty {
        BasicMetadataTypeEnum::IntType(int_ty) => {
            ensure_native_scalar_param_slot(slots, translator::ScalarKind::Integer, arg_index)?;
            let raw = native_thunk_raw_arg(thunk, slots.start)?;
            Ok(int_from_i64(builder, raw, int_ty)?.into())
        },
        BasicMetadataTypeEnum::PointerType(ptr_ty) => {
            ensure_native_scalar_param_slot(slots, translator::ScalarKind::Pointer, arg_index)?;
            let raw = native_thunk_raw_arg(thunk, slots.start)?;
            Ok(builder.build_int_to_ptr(raw, ptr_ty, "amice.vm.native.arg.ptr")?.into())
        },
        BasicMetadataTypeEnum::FloatType(float_ty) => {
            ensure_native_scalar_param_slot(slots, translator::ScalarKind::Float, arg_index)?;
            let raw = native_thunk_raw_arg(thunk, slots.start)?;
            Ok(float_from_i64_bits(builder, raw, float_ty)?.into())
        },
        BasicMetadataTypeEnum::StructType(struct_ty) => {
            let mut field_index = 0;
            let value = rebuild_native_aggregate_arg_value(
                builder,
                thunk,
                BasicTypeEnum::StructType(struct_ty),
                slots,
                &mut field_index,
            )
            .with_context(|| format!("native aggregate argument {arg_index}"))?;
            if field_index != slots.fields.len() {
                anyhow::bail!(
                    "native aggregate argument {arg_index} field count mismatch: signature has {}, thunk rebuilt {}",
                    slots.fields.len(),
                    field_index
                );
            }
            Ok(value.into())
        },
        BasicMetadataTypeEnum::ArrayType(array_ty) => {
            let mut field_index = 0;
            let value = rebuild_native_aggregate_arg_value(
                builder,
                thunk,
                BasicTypeEnum::ArrayType(array_ty),
                slots,
                &mut field_index,
            )
            .with_context(|| format!("native aggregate argument {arg_index}"))?;
            if field_index != slots.fields.len() {
                anyhow::bail!(
                    "native aggregate argument {arg_index} field count mismatch: signature has {}, thunk rebuilt {}",
                    slots.fields.len(),
                    field_index
                );
            }
            Ok(value.into())
        },
        BasicMetadataTypeEnum::VectorType(vector_ty) => {
            let mut field_index = 0;
            let value = rebuild_native_aggregate_arg_value(
                builder,
                thunk,
                BasicTypeEnum::VectorType(vector_ty),
                slots,
                &mut field_index,
            )
            .with_context(|| format!("native vector argument {arg_index}"))?;
            if field_index != slots.fields.len() {
                anyhow::bail!(
                    "native vector argument {arg_index} lane count mismatch: signature has {}, thunk rebuilt {}",
                    slots.fields.len(),
                    field_index
                );
            }
            Ok(value.into())
        },
        _ => anyhow::bail!("native thunk target has an unsupported parameter type"),
    }
}

fn ensure_native_scalar_param_slot(
    slots: &translator::FunctionParamSlots,
    kind: translator::ScalarKind,
    arg_index: usize,
) -> anyhow::Result<()> {
    if slots.fields.len() != 1 || slots.fields[0].kind != kind {
        anyhow::bail!("native scalar parameter {arg_index} kind mismatch");
    }
    Ok(())
}

fn rebuild_native_aggregate_arg_value<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    thunk: FunctionValue<'ctx>,
    value_type: BasicTypeEnum<'ctx>,
    slots: &translator::FunctionParamSlots,
    field_index: &mut usize,
) -> anyhow::Result<BasicValueEnum<'ctx>> {
    match value_type {
        BasicTypeEnum::StructType(struct_type) => {
            let mut aggregate = struct_type.get_undef();
            for index in 0..struct_type.count_fields() {
                let field_type = struct_type
                    .get_field_type_at_index(index)
                    .ok_or_else(|| anyhow::anyhow!("native argument struct field {index} is unavailable"))?;
                let field = rebuild_native_aggregate_arg_value(builder, thunk, field_type, slots, field_index)
                    .with_context(|| format!("native argument struct field {index}"))?;
                aggregate = builder
                    .build_insert_value(aggregate, field, index, "amice.vm.native.arg.field")?
                    .into_struct_value();
            }
            Ok(aggregate.into())
        },
        BasicTypeEnum::ArrayType(array_type) => {
            let mut aggregate = array_type.get_undef();
            let element_type = array_type.get_element_type();
            for index in 0..array_type.len() {
                let element = rebuild_native_aggregate_arg_value(builder, thunk, element_type, slots, field_index)
                    .with_context(|| format!("native argument array element {index}"))?;
                aggregate = builder
                    .build_insert_value(aggregate, element, index, "amice.vm.native.arg.element")?
                    .into_array_value();
            }
            Ok(aggregate.into())
        },
        BasicTypeEnum::VectorType(vector_type) => {
            let mut vector = vector_type.get_undef();
            let index_type = vector_type.get_context().i32_type();
            let element_type = vector_type.get_element_type();
            for index in 0..vector_type.get_size() {
                let lane = rebuild_native_aggregate_arg_value(builder, thunk, element_type, slots, field_index)
                    .with_context(|| format!("native argument vector lane {index}"))?;
                vector = builder.build_insert_element(
                    vector,
                    lane,
                    index_type.const_int(u64::from(index), false),
                    "amice.vm.native.arg.lane",
                )?;
            }
            Ok(vector.into())
        },
        scalar_type => {
            let field = slots
                .fields
                .get(*field_index)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("native aggregate argument has more leaves than signature"))?;
            let raw = native_thunk_raw_arg(thunk, slots.start + *field_index)?;
            let value = native_arg_from_i64(builder, raw, scalar_type, field)?;
            *field_index += 1;
            Ok(value)
        },
    }
}

fn native_thunk_raw_arg<'ctx>(
    thunk: FunctionValue<'ctx>,
    slot: usize,
) -> anyhow::Result<amice_plugin::inkwell::values::IntValue<'ctx>> {
    Ok(thunk
        .get_nth_param(slot as u32)
        .ok_or_else(|| anyhow::anyhow!("missing native thunk parameter slot {slot}"))?
        .into_int_value())
}

fn native_arg_from_i64<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    raw: amice_plugin::inkwell::values::IntValue<'ctx>,
    target_type: BasicTypeEnum<'ctx>,
    field: translator::ReturnField,
) -> anyhow::Result<BasicValueEnum<'ctx>> {
    match (target_type, field.kind) {
        (BasicTypeEnum::IntType(int_type), translator::ScalarKind::Integer) => {
            if int_type.get_bit_width() > 64 {
                anyhow::bail!("native aggregate integer argument leaf is wider than 64 bits");
            }
            Ok(int_from_i64(builder, raw, int_type)?.into())
        },
        (BasicTypeEnum::PointerType(ptr_type), translator::ScalarKind::Pointer) => Ok(builder
            .build_int_to_ptr(raw, ptr_type, "amice.vm.native.arg.ptr")?
            .into()),
        (BasicTypeEnum::FloatType(float_type), translator::ScalarKind::Float) => {
            Ok(float_from_i64_bits(builder, raw, float_type)?.into())
        },
        (other, _) => {
            anyhow::bail!("native aggregate argument leaf type mismatch: {other:?}")
        },
    }
}

fn native_return_to_i64<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    value: BasicValueEnum<'ctx>,
    field: translator::ReturnField,
) -> anyhow::Result<amice_plugin::inkwell::values::IntValue<'ctx>> {
    match field.kind {
        translator::ScalarKind::Pointer => {
            Ok(builder.build_ptr_to_int(value.into_pointer_value(), i64_type, "amice.vm.native.ret.ptr")?)
        },
        translator::ScalarKind::Integer => int_to_i64(builder, i64_type, value.into_int_value()),
        translator::ScalarKind::Float => float_to_i64_bits(builder, i64_type, value),
    }
}

fn collect_native_aggregate_return_values<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    value: BasicValueEnum<'ctx>,
    fields: &[translator::ReturnField],
) -> anyhow::Result<Vec<amice_plugin::inkwell::values::IntValue<'ctx>>> {
    let mut slot_index = 0;
    let mut values = Vec::with_capacity(fields.len());
    collect_native_aggregate_return_value(
        builder,
        i64_type,
        value,
        value.get_type(),
        fields,
        &mut slot_index,
        &mut values,
    )?;
    if slot_index != fields.len() {
        anyhow::bail!(
            "native aggregate return field count mismatch: signature has {}, thunk extracted {}",
            fields.len(),
            slot_index
        );
    }
    Ok(values)
}

fn collect_native_aggregate_return_value<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    i64_type: amice_plugin::inkwell::types::IntType<'ctx>,
    value: BasicValueEnum<'ctx>,
    value_type: BasicTypeEnum<'ctx>,
    fields: &[translator::ReturnField],
    slot_index: &mut usize,
    values: &mut Vec<amice_plugin::inkwell::values::IntValue<'ctx>>,
) -> anyhow::Result<()> {
    match value_type {
        BasicTypeEnum::StructType(struct_type) => {
            let aggregate = value.into_struct_value();
            for index in 0..struct_type.count_fields() {
                let field_type = struct_type
                    .get_field_type_at_index(index)
                    .ok_or_else(|| anyhow::anyhow!("native return struct field {index} is unavailable"))?;
                let field_value = builder.build_extract_value(aggregate, index, "amice.vm.native.ret.field")?;
                collect_native_aggregate_return_value(
                    builder,
                    i64_type,
                    field_value,
                    field_type,
                    fields,
                    slot_index,
                    values,
                )
                .with_context(|| format!("native return struct field {index}"))?;
            }
            Ok(())
        },
        BasicTypeEnum::ArrayType(array_type) => {
            let aggregate = value.into_array_value();
            let element_type = array_type.get_element_type();
            for index in 0..array_type.len() {
                let element = builder.build_extract_value(aggregate, index, "amice.vm.native.ret.element")?;
                collect_native_aggregate_return_value(
                    builder,
                    i64_type,
                    element,
                    element_type,
                    fields,
                    slot_index,
                    values,
                )
                .with_context(|| format!("native return array element {index}"))?;
            }
            Ok(())
        },
        BasicTypeEnum::VectorType(vector_type) => {
            let vector = value.into_vector_value();
            let index_type = i64_type.get_context().i32_type();
            let element_type = vector_type.get_element_type();
            for index in 0..vector_type.get_size() {
                let lane = builder.build_extract_element(
                    vector,
                    index_type.const_int(u64::from(index), false),
                    "amice.vm.native.ret.lane",
                )?;
                collect_native_aggregate_return_value(
                    builder,
                    i64_type,
                    lane,
                    element_type,
                    fields,
                    slot_index,
                    values,
                )
                .with_context(|| format!("native return vector lane {index}"))?;
            }
            Ok(())
        },
        scalar_type => {
            let field = fields
                .get(*slot_index)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("native aggregate return has more scalar leaves than signature"))?;
            ensure_native_return_leaf_type(scalar_type, field)?;
            values.push(native_return_to_i64(builder, i64_type, value, field)?);
            *slot_index += 1;
            Ok(())
        },
    }
}

fn ensure_native_return_leaf_type(value_type: BasicTypeEnum<'_>, field: translator::ReturnField) -> anyhow::Result<()> {
    match (value_type, field.kind) {
        (BasicTypeEnum::IntType(int_type), translator::ScalarKind::Integer) => {
            if int_type.get_bit_width() > 64 {
                anyhow::bail!("native aggregate integer return leaf is wider than 64 bits");
            }
            Ok(())
        },
        (BasicTypeEnum::PointerType(_), translator::ScalarKind::Pointer) => Ok(()),
        (BasicTypeEnum::FloatType(float_type), translator::ScalarKind::Float) => {
            let width = translator::float_type_width(float_type.as_type_ref())?;
            if width != field.width {
                anyhow::bail!(
                    "native aggregate float return leaf width mismatch: type is {}, signature is {}",
                    width,
                    field.width
                );
            }
            Ok(())
        },
        (other, kind) => anyhow::bail!("native aggregate return leaf type {other:?} does not match {kind:?}"),
    }
}

fn return_slot_to_value<'ctx>(
    builder: &amice_plugin::inkwell::builder::Builder<'ctx>,
    value: amice_plugin::inkwell::values::IntValue<'ctx>,
    target_type: BasicTypeEnum<'ctx>,
) -> anyhow::Result<BasicValueEnum<'ctx>> {
    match target_type {
        BasicTypeEnum::IntType(int_ty) => {
            if int_ty.get_bit_width() == 64 {
                Ok(value.into())
            } else {
                Ok(builder
                    .build_int_truncate(value, int_ty, "amice.vm.ret.field.trunc")?
                    .into())
            }
        },
        BasicTypeEnum::PointerType(ptr_ty) => Ok(builder
            .build_int_to_ptr(value, ptr_ty, "amice.vm.ret.field.ptr")?
            .into()),
        BasicTypeEnum::FloatType(float_ty) => Ok(float_from_i64_bits(builder, value, float_ty)?.into()),
        other => anyhow::bail!("unsupported aggregate return field type: {other:?}"),
    }
}

fn is_amice_vm_symbol(function: FunctionValue<'_>) -> bool {
    function
        .get_name()
        .to_str()
        .map(|name| name.starts_with(".amice.vm.") || name.starts_with(".L__"))
        .unwrap_or(false)
}

fn set_function_name(function: FunctionValue<'_>, name: &str) {
    // SAFETY: `function` 是 live LLVM function value，LLVMSetValueName2 会精确复制
    // `name.len()` 个字节，因此输入不需要 NUL 结尾。
    unsafe {
        LLVMSetValueName2(function.as_value_ref(), name.as_bytes().as_ptr().cast(), name.len());
    }
}

fn safe_symbol_suffix(name: &str) -> String {
    name.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

fn descriptor_group_suffix(profile: &ProfilePackage, safe_names: &[&str]) -> String {
    let first = safe_names.first().copied().unwrap_or("module");
    let hash = descriptor_table_seed(profile, safe_names);
    format!("{}.n{}.h{:016x}", first, safe_names.len(), hash)
}

/// 读构建期种子盐（2026-12-07）。空 = 不加盐（保持历史行为）。
///
/// # 为什么这是 VMP 强度真正的根
///
/// 这个 seed 决定三件事，全是攻击者还原字节码的必经环节：
///   ① token → fn_index 的映射（obfuscated_fn_token）
///   ② descriptor 表每个字段的加密（encrypt_descriptor_field：
///      code_offset / code_len / bytecode_key / guard）
///   ③ 解码链的密钥流（key_stream_byte 用 key 派生，key 来自 descriptor）
///
/// 而它原来的全部输入【都是可预测的】：
///   固定常量 0x8f2f... + profile.manifest.version/name + 三个 scope 枚举
///   + 函数名（符号表可查）
/// → 攻击者拿公开的 profile + 函数名，能自己算出一模一样的 seed
/// → descriptor 表可解、token 可反算、解码 key 可知
///
/// 加盐后每次构建 seed 不同，上述三步全部不可预测。
///
/// # 为什么用环境变量
///
/// 与 AMICE_VM_BUILD_SALT 同一理由：profile 是声明式的，塞随机数进去会
/// 破坏「同 profile 编译可复现」这个调试前提。环境变量天然是构建期输入。
///
/// ⚠️ 与 AMICE_VM_BUILD_SALT 刻意【分成两个变量】：
///    function_key 盐控制「字节码怎么编码」，这个控制「解释器怎么还原」。
///    分开后可以只开其中一个做对比实验，排查时能定位是哪一层。
fn descriptor_build_salt() -> u64 {
    // 不缓存：每模块只调一次，读 env 开销可忽略；缓存会让测试无法逐用例改。
    match std::env::var("AMICE_VM_DESCRIPTOR_SALT") {
        Err(_) => 0,
        Ok(v) => {
            let t = v.trim();
            if t.is_empty() {
                return 0;
            }
            let parsed = if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16)
            } else {
                t.parse::<u64>()
            };
            match parsed {
                Ok(x) => x,
                Err(_) => {
                    eprintln!(
                        "warning: AMICE_VM_DESCRIPTOR_SALT={t:?} 无法解析（要十进制或 0x 十六进制），按未设置处理"
                    );
                    0
                },
            }
        },
    }
}

fn descriptor_table_seed(profile: &ProfilePackage, safe_names: &[&str]) -> u64 {
    let mut state = runtime::splitmix64(0x8f2f_0e37_6c91_f0d5 ^ profile.manifest.version as u64);
    state = stable_mix_bytes(state, profile.manifest.name.as_bytes());
    state = stable_mix_bytes(state, format!("{:?}", profile.runtime.scope).as_bytes());
    state = stable_mix_bytes(state, format!("{:?}", profile.runtime.entry).as_bytes());
    state = stable_mix_bytes(state, format!("{:?}", profile.runtime.dispatch).as_bytes());
    state = stable_mix_bytes(state, format!("{:?}", profile.bytecode.scope).as_bytes());
    // 盐参与混合：非 0 时改变 token 映射、descriptor 加密与解码密钥流。
    // 放在函数名之前混入，使盐影响【后续所有】name 的组合结果。
    let salt = descriptor_build_salt();
    if salt != 0 {
        state = stable_mix_bytes(state, &salt.to_le_bytes());
    }
    for name in safe_names {
        state = stable_mix_bytes(state, name.as_bytes());
    }
    runtime::splitmix64(state ^ safe_names.len() as u64)
}

fn stable_mix_bytes(mut state: u64, bytes: &[u8]) -> u64 {
    for byte in bytes {
        state ^= u64::from(*byte);
        state = runtime::splitmix64(state);
    }
    state
}

fn private_symbol_name(kind: &str, suffix: &str) -> String {
    let mut hasher = DefaultHasher::new();
    kind.hash(&mut hasher);
    suffix.hash(&mut hasher);
    format!(".L__{:016x}", hasher.finish())
}

#[cfg(test)]
mod salt_tests {
    use super::*;

    /// 2026-12-07：descriptor seed 的盐必须真的改变结果。
    ///
    /// 这个 seed 决定 token 映射、descriptor 表加密、解码密钥流 ——
    /// 攻击者还原字节码的三道必经环节。原来它的输入全可预测
    /// （固定常量 + profile 名 + scope 枚举 + 函数名），能被离线算出。
    ///
    /// 本条钉住：不设盐可复现（向后兼容）、不同盐不同（盐生效）、
    /// 同盐可复现（盐是确定性输入）。
    fn test_profile() -> ProfilePackage {
        // 用内置 profile，避免依赖外部文件
        ProfilePackage::builtin_test().expect("builtin profile")
    }

    fn seed_with_salt(salt: Option<&str>) -> u64 {
        unsafe {
            match salt {
                Some(v) => std::env::set_var("AMICE_VM_DESCRIPTOR_SALT", v),
                None => std::env::remove_var("AMICE_VM_DESCRIPTOR_SALT"),
            }
        }
        let p = test_profile();
        let names = ["fn_a", "fn_b"];
        let s = descriptor_table_seed(&p, &names);
        unsafe { std::env::remove_var("AMICE_VM_DESCRIPTOR_SALT") };
        s
    }

    #[test]
    fn descriptor_salt_changes_seed_but_stays_reproducible() {
        // ① 无盐：必须可复现（否则历史产物无法重打）
        let a = seed_with_salt(None);
        let b = seed_with_salt(None);
        assert_eq!(a, b, "无盐时 seed 必须可复现");

        // ② 不同盐：必须不同（否则盐没生效）
        let c = seed_with_salt(Some("0x11111111"));
        let d = seed_with_salt(Some("0x22222222"));
        assert_ne!(c, d, "不同盐必须产出不同 seed —— 否则 descriptor 表仍可离线解密");

        // ③ 加盐后与无盐不同
        assert_ne!(a, c, "加盐后 seed 必须与无盐不同");

        // ④ 同一盐：必须可复现
        let e = seed_with_salt(Some("0x11111111"));
        assert_eq!(c, e, "同一盐必须可复现");
    }
}
