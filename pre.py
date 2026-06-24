import librosa
import numpy as np
from transformers import WhisperProcessor

# ================= 使用示例 =================
if __name__ == "__main__":
    # 请替换为你实际的 ONNX 模型路径
    ENCODER_ONNX = "encoder_model.onnx"  # 确认路径是否正确
    DECODER_ONNX = "decoder_model.onnx"  # 确认路径是否正确

    # 1. 加载 Whisper 的处理器（用于提取特征）
    print("正在加载 Processor 和音频文件...")
    processor = WhisperProcessor.from_pretrained("/home/ubuntu/桌面/jlq/whisper-medium/medium-onnx")

    # 2. 读取你目录下的真实音频文件
    # Whisper 强制要求采样率为 16000 Hz，librosa.load 会自动帮你重采样
    audio_path = r"/home/ubuntu/桌面/jlq/whisper-medium/20260113_095223.m4a"
    audio_array, sampling_rate = librosa.load(audio_path, sr=16000)

    # 3. 将音频转换为模型需要的 Mel 频谱输入
    inputs = processor(audio_array, sampling_rate=16000, return_tensors="np")
    real_mel_input = inputs.input_features.astype(np.float32)

    # ================= 新增保存代码 =================
    # 将提取好的梅尔频谱保存到本地目录
    np.save("saved_mel_features.npy", real_mel_input)
    print("✅ 预处理后的特征已保存为 saved_mel_features.npy")
    # ================================================

    print(f"提取的频谱形状: {real_mel_input.shape}")

