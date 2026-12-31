"""ASR configuration — replaces argparse.Namespace from ASR-QWEN."""

from __future__ import annotations

from dataclasses import dataclass, replace
import threading
from typing import Any


def normalize_hf_endpoint_mode(value: Any) -> str | None:
    """Normalize Hugging Face endpoint mode ('auto' | 'official' | 'mirror')."""
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if normalized in {"auto", "official", "mirror"}:
        return normalized
    return None


@dataclass
class AsrConfig:
    """Runtime ASR / VAD parameters (SDD §3.5 defaults)."""

    # --- 模型与上下文 ---
    model: str = "mlx-community/Qwen3-ASR-0.6B-8bit"  # MLX / HuggingFace 模型 ID
    language: str = "Chinese"  # 识别语言（输入语种）
    output_language: str = ""  # 输出语言（Chinese / English / French；空字符串表示跟随识别语言不翻译）
    system_prompt: str = ""  # 场景提示；可再拼上一句 final 作为前文
    session_context: str = ""  # 当前窗口/光标上下文（仅本机内存态，用于翻译域自适应，不落盘）
    previous_final_context_enabled: bool = True  # 是否把上一句 final 写入 system_prompt
    previous_final_context_chars: int = 120  # 前文截取字数
    final_audio_trim_enabled: bool = True  # final 推理前是否裁掉句尾静音
    final_trailing_silence_keep_seconds: float = 0.30  # 裁剪后保留的尾部静音
    sample_rate: int = 16_000  # 采样率（Hz）
    device: int | None = None  # 麦克风设备 index；None 用系统默认

    # --- 采集与 partial / 长句滚动 ---
    input_block_seconds: float = 0.02  # 麦克风每次读块时长
    partial_interval_seconds: float = 0.5  # live 刷新间隔；可用 MACOSASR_PARTIAL_INTERVAL 覆盖
    partial_min_audio_seconds: float = 0.60  # 发出 partial 所需最短音频
    partial_min_voiced_seconds: float = 0.45  # 首个 partial 前所需有效人声时长（排除 pre-roll 静音，防句首提示词回声）
    # 计算窗口目标长度；到期滚动音频并保留可修改尾部，不结束逻辑句。
    # 0 仅关闭目标滚动，资源硬上限仍然生效。
    partial_max_audio_seconds: float = 8.0
    # 最短滚动时长。与目标同为 8s：8 秒前不因短换气滚动计算窗口。
    partial_roll_min_seconds: float = 8.0
    # 到期时可利用短静音提前滚动计算窗口，不把换气当成语义句末。
    partial_roll_silence_seconds: float = 0.40
    rolling_overlap_seconds: float = 2.5  # 真实尾部音频重叠，用后文修正边界词和标点
    rolling_max_audio_seconds: float = 16.0  # 对齐失败时允许扩窗的资源硬上限
    rolling_retry_audio_seconds: float = 1.0  # 不安全对齐后至少新增音频再重试

    # --- 原生块缓存 + Prefix Rollback 流式（Qwen3-ASR）---
    native_streaming_enabled: bool = True  # 启用 8s AudioEncoder 块缓存与前缀回退续写
    streaming_unfixed_chunks: int = 2  # 前 N 次 partial 自由重解，稳定后再锁定前缀
    streaming_unfixed_tokens: int = 6  # 尾部保留可修订的 Token 数（约 2~3 秒）
    streaming_seal_min_seconds: float = 40.0  # 超长连续口述遇短停顿可安全封窗的起始时长
    streaming_max_audio_seconds: float = 48.0  # 单段原生流式音频上限（超限封窗并续写）
    speculative_final_prefetch_enabled: bool = True  # 静音等待期内提前推测运行 final + 顺稿，定稿瞬间零等待命中
    speculative_prefetch_silence_seconds: float = 0.32  # 停嘴超过该时长即在后台预跑 Stage 1（final ASR）
    speculative_polish_lead_seconds: float = 0.75  # 距预期断句剩余 ≤ 该时长时才跑 Stage 2（顺稿/翻译），避免句中思考停顿被长 LLM 阻塞

    # --- VAD ---
    # 1B / P0-2：默认启用 Silero ONNX 神经网络 VAD（纯 CPU NumPy 推理，零 MLX GPU 竞争，无需 onnxruntime）；
    # 若模型不可用或显式设置了 vad_rms_threshold > 0 / vad_backend="rms"，
    # 自动优雅降级为原 RMS 能量门限，不影响既有功能与测试。
    vad_backend: str = "silero"  # "silero"（默认，自动回退 rms）| "rms"
    vad_silero_repo: str = "onnx-community/silero-vad"  # HuggingFace Silero ONNX 仓库（MIT）
    vad_silero_filename: str = "onnx/model.onnx"  # 仓库内 ONNX 权重路径（~2.2 MB）
    vad_silero_model_path: str = ""  # 可选：显式本地 .onnx 路径覆盖（离线/自托管场景）
    vad_speech_threshold: float = 0.50  # Silero 进入语音态的概率阈值（0~1）
    vad_release_threshold: float = 0.35  # Silero 退出语音态的迟滞阈值（防轻声字尾抖动误切）
    vad_rms_threshold: float = 0.0  # 0 表示启动时由噪声校准覆盖；>0 时强制走固定 RMS 门限
    vad_end_silence_seconds: float = 1.50  # 判定句末所需静音
    vad_start_speech_seconds: float = 0.20  # 判定句首所需连续语音
    vad_min_utterance_seconds: float = 0.60  # 最短有效 utterance，过短丢弃
    vad_pre_roll_seconds: float = 0.50  # 句首预卷，避免吞掉开头
    vad_soft_max_utterance_seconds: float = 12.0  # 兼容旧配置：短静音触发计算窗口滚动
    vad_soft_break_silence_seconds: float = 0.50  # 软滚动所需静音，不触发 final
    vad_max_utterance_seconds: float = 20.0  # 兼容旧配置：计算窗口滚动阈值

    # --- 语义标点双速断句（Semantic Endpointing）---
    semantic_endpointing_enabled: bool = True  # 完整句末走快通道，未闭合/思考停顿保持完整等待
    semantic_fast_silence_ratio: float = 0.43  # 完整陈述句快通道比例（1.5s → 0.65s，2.0s → 0.86s）
    semantic_fast_question_ratio: float = 0.40  # 问句/感叹句快通道比例（1.5s → 0.65s，2.0s → 0.80s）
    semantic_fast_min_silence_seconds: float = 0.65  # 快通道静音下限，刚好覆盖后台预跑且避开换气停顿

    # --- 噪声校准 ---
    noise_calibration_seconds: float = 3.0  # 启动时校准时长
    noise_multiplier: float = 3.0  # 阈值 = RMS × multiplier + margin
    noise_margin: float = 0.003  # 绝对余量
    noise_max_threshold: float = 0.05  # 阈值上限；防止嘈杂校准环境屏蔽正常语音

    # --- 推理与过滤 ---
    stream_chunk_duration: float = 1200.0  # Qwen3-ASR 流式分块时长（秒）；很大则整段一次
    stream_min_chunk_duration: float = 1.0  # 最小分块时长
    warmup_enabled: bool = True  # 启动时用静音跑一次推理预热
    warmup_audio_seconds: float = 1.0  # 预热音频时长
    # --- 会话启动按需预热（降低空闲后首句延迟，真实语音优先）---
    session_warmup_enabled: bool = True  # ⌥Z 开启会话后在 MLX 工作线程按需预建 Prompt KV / 唤醒冷页
    session_warmup_idle_seconds: float = 30.0  # 距上次 ASR 推理超过该空闲秒数时同步轻触 AudioEncoder
    session_warmup_encoder_frames: int = 20  # 空闲恢复时 AudioEncoder 最小预热帧数（20 帧 ≈ 0.2s）
    min_final_chars: int = 2  # final 最短字符数，过短丢弃
    filter_fillers: bool = True  # 是否过滤「嗯/啊」等填充词

    # --- 句末可选本地轻度口语顺稿（Top 1）---
    unit_normalization_enabled: bool = True  # 中文定稿时规范技术单位，独立于顺稿
    oral_polish_enabled: bool = False  # 默认关闭（0 内存）；开启后规则快洗 + 本地 LLM 语义顺稿 + 强守卫
    oral_polish_model: str = "mlx-community/Qwen3-1.7B-4bit"  # 按需懒加载，关闭即释放
    oral_polish_min_chars: int = 10  # 短于此字数仅跑 0ms 规则，不触发 LLM
    polisher_idle_unload_seconds: float = 3600.0  # 非听写空闲超此时长自动释放顺稿/翻译模型（<=0 禁用），兼顾连续办公低延迟与长离席内存释放
    mlx_cache_limit_mb: int = 128  # MLX 可复用缓冲池上限（MiB），非正值保留 MLX 现有设置（P1-A 实测 128 MiB 在 51s 长句零减速且省 ~640 MiB）
    audio_encoder_quant_bits: int = 8  # P0-1：加载时将 AudioEncoder BF16 线性层量化为 8-bit（0=原版 BF16，6/4=实验档）
    hf_endpoint_mode: str = "auto"  # "auto" | "official" | "mirror"（国内自动切 hf-mirror.com）

    def __post_init__(self) -> None:
        self._sync_lock = threading.RLock()
        self._sync_version = 0
        self._input_language_epoch = 0

    @property
    def sync_lock(self) -> threading.RLock:
        lock = getattr(self, "_sync_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._sync_lock = lock
        return lock

    @property
    def config_version(self) -> int:
        with self.sync_lock:
            return int(getattr(self, "_sync_version", 0))

    @property
    def input_language_epoch(self) -> int:
        """Monotonic counter incremented ONLY when input language or session history resets.

        Regular settings changes (output_language, oral_polish, intervals, dynamic prompt)
        do NOT increment this epoch, so an in-flight sentence can still adapt to a new
        output target while never writing cleared history back into a new input language.
        """
        with self.sync_lock:
            return int(getattr(self, "_input_language_epoch", 0))

    def bump_version(self) -> int:
        with self.sync_lock:
            ver = int(getattr(self, "_sync_version", 0)) + 1
            self._sync_version = ver
            return ver

    def bump_input_language_epoch(self) -> int:
        with self.sync_lock:
            epoch = int(getattr(self, "_input_language_epoch", 0)) + 1
            self._input_language_epoch = epoch
            return epoch

    def snapshot(self) -> tuple[int, "AsrConfig"]:
        """Atomically capture (version, immutable-copy) so multi-field updates are never torn."""
        with self.sync_lock:
            ver = int(getattr(self, "_sync_version", 0))
            return ver, replace(self)

    def snapshot_for_decode(self) -> tuple[int, int, "AsrConfig"]:
        """Atomically capture (version, input_language_epoch, copy) at decode start."""
        with self.sync_lock:
            ver = int(getattr(self, "_sync_version", 0))
            in_epoch = int(getattr(self, "_input_language_epoch", 0))
            return ver, in_epoch, replace(self)

    def effective_output_language(self) -> str:
        out = self.output_language.strip()
        return out if out else self.language

    @property
    def translation_active(self) -> bool:
        out = self.output_language.strip()
        if not out:
            return False
        return out.lower() != self.language.strip().lower()

    @property
    def requires_post_processor_llm(self) -> bool:
        return self.oral_polish_enabled or self.translation_active

    def log_summary(self) -> str:
        return (
            f"model={self.model} "
            f"language={self.language} "
            f"output_language={self.effective_output_language()} "
            f"context_chars={len(self.system_prompt)} "
            f"previous_final_context={self.previous_final_context_enabled} "
            f"previous_final_context_chars={self.previous_final_context_chars} "
            f"final_audio_trim={self.final_audio_trim_enabled} "
            f"final_trailing_silence_keep={self.final_trailing_silence_keep_seconds:.2f}s "
            f"sample_rate={self.sample_rate} "
            f"device={self.device} "
            f"input_block={self.input_block_seconds:.2f}s "
            f"partial_interval={self.partial_interval_seconds:.2f}s "
            f"partial_min_audio={self.partial_min_audio_seconds:.2f}s "
            f"partial_min_voiced={self.partial_min_voiced_seconds:.2f}s "
            f"partial_max_audio={self.partial_max_audio_seconds:.2f}s "
            f"partial_roll_min={self.partial_roll_min_seconds:.2f}s "
            f"partial_roll_silence={self.partial_roll_silence_seconds:.2f}s "
            f"rolling_overlap={self.rolling_overlap_seconds:.2f}s "
            f"rolling_max_audio={self.rolling_max_audio_seconds:.2f}s "
            f"rolling_retry_audio={self.rolling_retry_audio_seconds:.2f}s "
            f"native_streaming={self.native_streaming_enabled} "
            f"streaming_unfixed_chunks={self.streaming_unfixed_chunks} "
            f"streaming_unfixed_tokens={self.streaming_unfixed_tokens} "
            f"streaming_max_audio={self.streaming_max_audio_seconds:.2f}s "
            f"vad_backend={self.vad_backend} "
            f"vad_speech_threshold={self.vad_speech_threshold:.2f} "
            f"vad_release_threshold={self.vad_release_threshold:.2f} "
            f"vad_rms_threshold={self.vad_rms_threshold:.4f} "
            f"vad_end_silence={self.vad_end_silence_seconds:.2f}s "
            f"vad_start_speech={self.vad_start_speech_seconds:.2f}s "
            f"vad_min_utterance={self.vad_min_utterance_seconds:.2f}s "
            f"vad_pre_roll={self.vad_pre_roll_seconds:.2f}s "
            f"vad_soft_max_utterance={self.vad_soft_max_utterance_seconds:.2f}s "
            f"vad_soft_break_silence={self.vad_soft_break_silence_seconds:.2f}s "
            f"vad_max_utterance={self.vad_max_utterance_seconds:.2f}s "
            f"semantic_endpointing={self.semantic_endpointing_enabled} "
            f"semantic_fast_min={self.semantic_fast_min_silence_seconds:.2f}s "
            f"noise_calibration={self.noise_calibration_seconds:.2f}s "
            f"noise_multiplier={self.noise_multiplier:.2f} "
            f"noise_margin={self.noise_margin:.4f} "
            f"noise_max_threshold={self.noise_max_threshold:.4f} "
            f"stream_chunk_duration={self.stream_chunk_duration:.2f} "
            f"stream_min_chunk_duration={self.stream_min_chunk_duration:.2f} "
            f"warmup_enabled={self.warmup_enabled} "
            f"warmup_audio={self.warmup_audio_seconds:.2f}s "
            f"session_warmup={self.session_warmup_enabled} "
            f"session_warmup_idle={self.session_warmup_idle_seconds:.0f}s "
            f"min_final_chars={self.min_final_chars} "
            f"filter_fillers={self.filter_fillers} "
            f"oral_polish={self.oral_polish_enabled} "
            f"polisher_idle_unload={self.polisher_idle_unload_seconds:.0f}s "
            f"audio_encoder_quant_bits={self.audio_encoder_quant_bits} "
            f"speculative_prefetch={self.speculative_final_prefetch_enabled}"
        )
