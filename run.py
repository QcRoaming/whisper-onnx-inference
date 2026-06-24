import numpy as np
import onnxruntime as ort
from transformers import WhisperTokenizer


def run_whisper_onnx_inference(mel_input, encoder_path, decoder_path, model_name=r"/home/ubuntu/桌面/jlq/whisper-medium/medium-onnx"):
    """
    执行 Whisper ONNX 模型的完整推理流程
    :param mel_input: 归一化后的梅尔频谱，形状需为 [1, 80, 3000]
    :param encoder_path: encoder.onnx 的文件路径
    :param decoder_path: decoder.onnx 的文件路径
    :param model_name: 用于加载对应 Tokenizer 的 HuggingFace 模型名称
    """

    # 1. 初始化 ONNX 推理会话 (Inference Session) 
    # 建议根据硬件配置 providers，例如 ['CUDAExecutionProvider', 'CPUExecutionProvider']
    encoder_sess = ort.InferenceSession(encoder_path, providers=['CPUExecutionProvider'])
    decoder_sess = ort.InferenceSession(decoder_path, providers=['CPUExecutionProvider'])

    # 获取模型的输入输出名称，以防导出的 ONNX 节点名称不同
    enc_input_name = encoder_sess.get_inputs()[0].name  # 通常为 'input_features'
    enc_output_name = encoder_sess.get_outputs()[0].name  # 通常为 'last_hidden_state'

    dec_input_ids_name = decoder_sess.get_inputs()[0].name  # 通常为 'input_ids'
    dec_enc_states_name = decoder_sess.get_inputs()[1].name  # 通常为 'encoder_hidden_states'
    dec_output_name = decoder_sess.get_outputs()[0].name  # 通常为 'logits'

    # 2. 运行 Encoder 提取声音特征
    print("Running Encoder...")
    # 输入形状为 [1, 80, 3000]，输出通常为 [1, 1500, 1024] (medium 维度为 1024)
    encoder_hidden_states = encoder_sess.run(
        [enc_output_name],
        {enc_input_name: mel_input}
    )[0]

    # 3. 初始化 Decoder 的输入 (Prompt Tokens)
    tokenizer = WhisperTokenizer.from_pretrained(model_name)

    # 构造初始 Token 序列: <|startoftranscript|> <|zh|> <|transcribe|> <|notimestamps|>
    # 注意：这里的语言 token 可以根据需求修改
    start_tokens = [
        tokenizer.convert_tokens_to_ids("<|startoftranscript|>"),
        tokenizer.convert_tokens_to_ids("<|en|>"),
        tokenizer.convert_tokens_to_ids("<|transcribe|>"),
        tokenizer.convert_tokens_to_ids("<|notimestamps|>")
    ]

    # 将输入转为 shape [1, sequence_length]
    input_ids = np.array([start_tokens], dtype=np.int64)
    eos_token_id = tokenizer.eos_token_id  # <|endoftext|>

    # 4. Decoder 自回归循环生成 (即你图中 While 循环的部分)
    print("Running Decoder Loop...")
    max_length = 448  # Whisper 支持的最大生成长度

    for step in range(max_length):
        # 运行 Decoder
        logits = decoder_sess.run(
            [dec_output_name],
            {
                dec_input_ids_name: input_ids,
                dec_enc_states_name: encoder_hidden_states
            }
        )[0]

        # 取最后一个时间步的输出 logits，形状为 [1, vocab_size]
        next_token_logits = logits[:, -1, :]

        # Argmax 操作获取概率最大的 token (对应你图中的 Argmax)
        next_token_id = np.argmax(next_token_logits, axis=-1, keepdims=True)

        # 遇到结束符则停止生成
        if next_token_id[0, 0] == eos_token_id:
            break

        # 拼接最新生成的 Token (对应你图中的 Cat)
        input_ids = np.concatenate([input_ids, next_token_id], axis=1)

    # 5. Token 解码为最终文本 (对应你图中的 Postprocessing)
    # 跳过我们手动输入的 prompt tokens 来解码实际输出的内容
    generated_ids = input_ids[0][len(start_tokens):]
    transcription = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return transcription


# ================= 使用示例 =================
if __name__ == "__main__":
    # 模拟一个归一化后的梅尔频谱输入 [1, 80, 3000]
    dummy_mel = np.load("saved_mel_features.npy")

    # 请替换为你实际的 ONNX 模型路径
    ENCODER_ONNX = r"/home/ubuntu/桌面/jlq/whisper-medium/medium-onnx/encoder_model.onnx"
    DECODER_ONNX = r"/home/ubuntu/桌面/jlq/whisper-medium/medium-onnx/decoder_model.onnx"

    try:
        result = run_whisper_onnx_inference(dummy_mel, ENCODER_ONNX, DECODER_ONNX)
        print(f"识别结果: {result}")
    except Exception as e:
        print(f"推理失败，请检查 ONNX 路径和输入节点名称: {e}")