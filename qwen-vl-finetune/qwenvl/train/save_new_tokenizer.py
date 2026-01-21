
import os
import shutil
import torch
import transformers
from transformers import (
    Qwen3VLForConditionalGeneration,  
    Qwen2_5_VLForConditionalGeneration
)

model_path = "/home/ldl/geo_vla/Qwen3-VL-4B-Instruct"
parent_path = os.path.dirname(model_path)
new_model_path = os.path.join(parent_path, "Qwen3-VL-4B-Instruct_coord_tokens")

model_path = "/home/ldl/geo_vla/Qwen2.5-VL-7B-Instruct"
parent_path = os.path.dirname(model_path)
new_model_path = os.path.join(parent_path, "Qwen2.5-VL-7B-Instruct_coord_tokens")


# 将model_path中全部文件复制到new_model_path
if os.path.exists(new_model_path):
    shutil.rmtree(new_model_path)
shutil.copytree(model_path, new_model_path)

temp_tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
new_tokens = ["<loc>", "</loc>", "<path>", "</path>"]
new_tokens = ["<route>", "</route>"]
num_added_tokens = temp_tokenizer.add_special_tokens({'additional_special_tokens': new_tokens})

coord_tokens = [f"<bin_{i}>" for i in range(1001)]
# print(coord_tokens)
num_added = temp_tokenizer.add_special_tokens({'additional_special_tokens': coord_tokens})


model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            attn_implementation="flash_attention_2",
            dtype=(torch.bfloat16),
        )


model.resize_token_embeddings(len(temp_tokenizer))

# ------------------------------------------------------------------
# 聪明的一步：初始化新 Token 的权重
# 默认情况下，新 Token 的 Embedding 是随机初始化的。
# 为了让训练更稳定，可以用已有的 Token 权重来初始化它们
# initialize_new_tokens_with_distribution(model, tokenizer, new_tokens)
# initialize_new_tokens_with_average(model, tokenizer, new_tokens)


temp_tokenizer.save_pretrained(new_model_path)
model.save_pretrained(new_model_path)
