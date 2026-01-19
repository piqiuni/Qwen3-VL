from transformers import AutoTokenizer
import os

def test_special_tokens(base_path="/home/ldl/geo_vla/Qwen3-VL-4B-Instruct"):
    """
    测试添加特殊token的功能，包括<loc>、</loc>、<path>、</path>以及坐标tokens。
    """
    print("=== 测试特殊Token添加 ===")
    
    # 加载基础tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
    
    # 添加特殊tokens
    new_tokens = ["<loc>", "</loc>", "<path>", "</path>"]
    num_added_tokens = tokenizer.add_special_tokens({'additional_special_tokens': new_tokens})
    print(f"✅ Added {num_added_tokens} new tokens: {new_tokens}")
    
    # 测试编码解码
    input_text = "<loc>41,86</loc>"
    ids = tokenizer.encode(input_text, add_special_tokens=False)
    print(f"编码结果: {ids}")
    print(f"解码结果: {tokenizer.decode(ids)}")
    
    # 添加坐标tokens
    coordinate_tokens = []
    for x in range(0, 101):
        for y in range(0, 101):
            coordinate_tokens.append(f"{x},{y}")
    tokenizer.add_special_tokens({'additional_special_tokens': coordinate_tokens})
    print(f"✅ Added {len(coordinate_tokens)} coordinate tokens.")
    
    # 再次测试编码解码
    ids = tokenizer.encode(input_text, add_special_tokens=False)
    print(f"添加坐标tokens后编码结果: {ids}")
    print(f"添加坐标tokens后解码结果: {tokenizer.decode(ids)}")

def decode_tokens(tokenizer_path, input_ids):
    """
    读取指定的tokenizer，并解码指定的输入ids。
    
    Args:
        tokenizer_path (str): tokenizer的路径
        input_ids (list): 要解码的token ids列表
    
    Returns:
        str: 解码后的文本
    """
    print(f"=== 解码Tokens (Tokenizer: {tokenizer_path}) ===")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    
    # 解码
    decoded_text = tokenizer.decode(input_ids, skip_special_tokens=False)
    print(f"输入IDs: {input_ids}")
    print(f"解码结果: {decoded_text}")
    
    return decoded_text

# 示例使用
if __name__ == "__main__":
    # 测试特殊token添加
    # test_special_tokens()
    
    # 测试解码函数
    temp_tokenizer_path = "/home/ldl/geo_vla/Qwen3-VL-4B-Instruct"
    sample_ids = [151643, 151644, 198, 151645]  # 示例IDs，实际使用时替换
    sample_ids = [271, 151645, 2610, 151645, 198, 100462, 271, 244, 151645, 198, 151645, 271, 271, 16, 271, 16, 6826, 198, 100462, 271, 16, 271, 271, 198, 271, 271, 198, 198, 271, 271, 271, 271, 271, 271, 271, 271, 271, 271, 271, 23210, 271, 271, 111580, 198, 271, 106950, 271, 271, 271, 16, 2955, 13, 5085, 151645, 25, 151645, 7216, 504, 151645, 151645, 25, 25, 320, 16, 15, 11, 11, 220, 16, 20, 22, 8, 3972, 12955, 25, 320, 22, 23, 15, 11, 220, 20, 23, 23, 8, 151645, 151645, 25, 151645, 12, 16, 13, 576, 264, 16, 12, 17, 11291, 11435, 151645, 389, 24869, 2168, 151645, 220, 17, 13, 1204, 6021, 1969, 614, 518, 4734, 315, 81286, 13934, 151645, 1817, 11435, 151645, 198, 151644, 198, 198, 28715, 9115, 16, 25, 7139, 22, 19, 24, 11, 220, 20, 23, 16, 8, 320, 22, 24, 15, 11, 220, 20, 17, 24, 701, 320, 20, 20, 15, 11, 220, 20, 23, 22, 701, 320, 20, 23, 21, 11, 220, 20, 21, 15, 701, 320, 20, 15, 15, 11, 220, 20, 24, 24, 701, 11397, 198, 151643]

    decode_tokens(temp_tokenizer_path, sample_ids)
