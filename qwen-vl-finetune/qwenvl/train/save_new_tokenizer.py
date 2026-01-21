import os
import shutil
import torch
import torch.nn.functional as F
import transformers
from transformers import Qwen2_5_VLForConditionalGeneration
import math

# ==================== 配置 ====================
model_path = "/home/ldl/geo_vla/Qwen2.5-VL-7B-Instruct"
parent_path = os.path.dirname(model_path)
new_model_path = os.path.join(parent_path, "Qwen2.5-VL-7B-Instruct_coord_tokens")

NUM_BINS = 1001

# ==================== 工具函数 ====================

def cosine_similarity(embed1, embed2):
    """计算余弦相似度"""
    e1 = embed1.float().unsqueeze(0)
    e2 = embed2.float().unsqueeze(0)
    return F.cosine_similarity(e1, e2).item()


def print_bin_similarity_matrix(model, tokenizer, bins_to_test=[0, 1, 2, 10, 100, 500, 998, 999, 1000]):
    """打印bin token相似度矩阵"""
    input_embeddings = model.get_input_embeddings()
    
    print("\nBin Tokens 相似度矩阵:")
    print("-" * 120)
    
    header = "Token".ljust(12)
    for b in bins_to_test:
        header += f"<bin_{b}>".ljust(12)
    print(header)
    print("-" * 120)
    
    for b1 in bins_to_test:
        tid1 = tokenizer.convert_tokens_to_ids(f"<bin_{b1}>")
        embed1 = input_embeddings.weight[tid1]
        
        row = f"<bin_{b1}>".ljust(12)
        for b2 in bins_to_test:
            tid2 = tokenizer.convert_tokens_to_ids(f"<bin_{b2}>")
            embed2 = input_embeddings.weight[tid2]
            sim = cosine_similarity(embed1, embed2)
            row += f"{sim:.4f}".ljust(12)
        print(row)


def initialize_tokens_v3(model, tokenizer, coord_tokens, old_vocab_size):
    """
    修复版初始化 - 使用 .data 避免 autograd 问题
    """
    print("\n" + "="*60)
    print("初始化新Token Embeddings (V3 - 修复版)")
    print("="*60)
    
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    
    embed_dim = input_embeddings.weight.shape[1]
    device = input_embeddings.weight.device
    original_dtype = input_embeddings.weight.dtype
    
    print(f"  Embedding维度: {embed_dim}")
    print(f"  原始数据类型: {original_dtype}")
    print(f"  设备: {device}")
    
    # ===== 关键修复：使用 torch.no_grad() 并操作 .data =====
    with torch.no_grad():
        # 将embedding转为float32进行精确计算
        # 创建float32副本
        input_weight_float = input_embeddings.weight.data.float().clone()
        if output_embeddings is not None:
            output_weight_float = output_embeddings.weight.data.float().clone()
        
        print("  已创建float32副本进行初始化")
        
        # 获取原始embedding的统计信息
        original_embeds = input_weight_float[:old_vocab_size]
        embed_mean = original_embeds.mean(dim=0)
        embed_std = original_embeds.std().item()
        print(f"  原始embedding标准差: {embed_std:.6f}")
        
        # ==================== 1. 获取数字基础embedding ====================
        print("\n[1] 获取数字0-9的基础embedding")
        
        number_embeds = []
        for digit in '0123456789':
            token_ids = tokenizer.encode(digit, add_special_tokens=False)
            for tid in token_ids:
                if tid < old_vocab_size:
                    number_embeds.append(input_weight_float[tid].clone())
        
        if number_embeds:
            number_base = torch.stack(number_embeds).mean(dim=0)
            print(f"  使用 {len(number_embeds)} 个数字token的平均值")
        else:
            number_base = embed_mean.clone()
            print("  使用全局平均值")
        
        # ==================== 2. 初始化 <route> 和 </route> ====================
        print("\n[2] 初始化 <route> 和 </route>")
        
        def get_words_embedding(words):
            embeds = []
            for word in words:
                token_ids = tokenizer.encode(word, add_special_tokens=False)
                for tid in token_ids:
                    if tid < old_vocab_size:
                        embeds.append(input_weight_float[tid].clone())
            if embeds:
                return torch.stack(embeds).mean(dim=0)
            return embed_mean.clone()
        
        route_embed = get_words_embedding(['route', 'path', 'road', 'way'])
        start_embed = get_words_embedding(['start', 'begin', 'first'])
        end_embed = get_words_embedding(['end', 'stop', 'last', 'finish'])
        
        # <route> = route + start 的混合
        route_token_id = tokenizer.convert_tokens_to_ids("<route>")
        route_init = 0.6 * route_embed + 0.4 * start_embed
        route_init = route_init + torch.randn(embed_dim, device=device, dtype=torch.float32) * embed_std * 0.15
        
        # 使用 .data 进行赋值，避免 autograd 问题
        input_weight_float[route_token_id] = route_init
        if output_embeddings is not None:
            output_weight_float[route_token_id] = route_init.clone()
        print(f"  <route> -> token_id: {route_token_id}")
        
        # </route> = route + end 的混合
        end_route_token_id = tokenizer.convert_tokens_to_ids("</route>")
        end_route_init = 0.6 * route_embed + 0.4 * end_embed
        end_route_init = end_route_init + torch.randn(embed_dim, device=device, dtype=torch.float32) * embed_std * 0.15
        
        input_weight_float[end_route_token_id] = end_route_init
        if output_embeddings is not None:
            output_weight_float[end_route_token_id] = end_route_init.clone()
        print(f"  </route> -> token_id: {end_route_token_id}")
        
        # 验证
        sim = cosine_similarity(route_init, end_route_init)
        print(f"  <route> vs </route> 相似度: {sim:.4f}")
        
        # ==================== 3. 初始化 bin tokens ====================
        print("\n[3] 初始化 bin tokens")
        num_bins = len(coord_tokens)
        
        position_scale = embed_std * 3.0
        
        for i, token in enumerate(coord_tokens):
            token_id = tokenizer.convert_tokens_to_ids(token)
            position = i / (num_bins - 1) if num_bins > 1 else 0
            
            pos_encoding = torch.zeros(embed_dim, device=device, dtype=torch.float32)
            
            # ===== 修改：不使用中心化 =====
            quarter = embed_dim // 4
            
            # 方式A: 纯线性位置 [0, 1]（不中心化）
            pos_encoding[:quarter] = position * position_scale * 2
            
            # 方式B: 反向线性位置 [1, 0]
            pos_encoding[quarter:2*quarter] = (1 - position) * position_scale * 2
            
            # 方式C: 平方位置（非线性但保持正值）
            pos_encoding[2*quarter:3*quarter] = (position ** 2) * position_scale
            
            # 方式D: 多频率 sin/cos（使用绝对值或平移到正值）
            for j in range(3*quarter, embed_dim):
                freq_idx = j - 3*quarter
                freq = 2 ** ((freq_idx % 10) + 1)
                angle = position * freq * 2 * math.pi
                
                if freq_idx % 2 == 0:
                    # sin 值范围 [-1,1]，平移到 [0,1]
                    pos_encoding[j] = (math.sin(angle) + 1) * 0.5 * position_scale
                else:
                    # cos 值范围 [-1,1]，平移到 [0,1]
                    pos_encoding[j] = (math.cos(angle) + 1) * 0.5 * position_scale
            
            # 添加小的唯一噪声
            torch.manual_seed(i + 12345)
            unique_noise = torch.randn(embed_dim, device=device) * embed_std * 0.05
            
            init_embedding = number_base + pos_encoding + unique_noise
            
            input_weight_float[token_id] = init_embedding
            if output_embeddings is not None:
                output_weight_float[token_id] = init_embedding.clone()
            
            if i % 250 == 0 or i == num_bins - 1:
                print(f"    进度: {i+1}/{num_bins}")
        
        # ==================== 4. 验证（在float32下） ====================
        print("\n[4] 验证初始化效果 (float32)")
        
        test_pairs = [
            (0, 1), (0, 2), (0, 10), (0, 100), (0, 500), (0, 1000),
            (500, 501), (999, 1000)
        ]
        
        print("\n  Float32下的相似度:")
        for b1, b2 in test_pairs:
            if b2 < num_bins:
                tid1 = tokenizer.convert_tokens_to_ids(f"<bin_{b1}>")
                tid2 = tokenizer.convert_tokens_to_ids(f"<bin_{b2}>")
                e1 = input_weight_float[tid1]
                e2 = input_weight_float[tid2]
                sim = cosine_similarity(e1, e2)
                diff = abs(b2 - b1)
                print(f"    <bin_{b1}> vs <bin_{b2}> (差{diff}): {sim:.6f}")
        
        # ==================== 5. 转换回原始dtype并赋值 ====================
        print("\n[5] 转换回原始dtype")
        
        # 关键：将计算好的float32权重转换回原始dtype，并赋值给模型
        input_embeddings.weight.data = input_weight_float.to(original_dtype)
        if output_embeddings is not None:
            output_embeddings.weight.data = output_weight_float.to(original_dtype)
        
        print(f"  已转换回 {original_dtype}")
        
        # ==================== 6. 再次验证（在原始dtype下） ====================
        print("\n[6] 验证转换后的相似度")
        
        print(f"\n  {original_dtype}下的相似度:")
        for b1, b2 in test_pairs:
            if b2 < num_bins:
                tid1 = tokenizer.convert_tokens_to_ids(f"<bin_{b1}>")
                tid2 = tokenizer.convert_tokens_to_ids(f"<bin_{b2}>")
                e1 = input_embeddings.weight[tid1]
                e2 = input_embeddings.weight[tid2]
                sim = cosine_similarity(e1, e2)
                diff = abs(b2 - b1)
                print(f"    <bin_{b1}> vs <bin_{b2}> (差{diff}): {sim:.6f}")
    
    print("\n初始化完成!")


# ==================== 主流程 ====================

if __name__ == "__main__":
    
    print("="*60)
    print("Step 1: 复制模型文件夹")
    print("="*60)
    if os.path.exists(new_model_path):
        shutil.rmtree(new_model_path)
    shutil.copytree(model_path, new_model_path)
    print(f"  从: {model_path}")
    print(f"  到: {new_model_path}")
    
    print("\n" + "="*60)
    print("Step 2: 加载Tokenizer并添加新Token")
    print("="*60)
    
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    old_vocab_size = len(tokenizer)
    print(f"  原始vocab大小: {old_vocab_size}")
    
    new_special_tokens = ["<route>", "</route>"]
    tokenizer.add_special_tokens({'additional_special_tokens': new_special_tokens})
    
    coord_tokens = [f"<bin_{i}>" for i in range(NUM_BINS)]
    tokenizer.add_special_tokens({'additional_special_tokens': coord_tokens})
    print(f"  新vocab大小: {len(tokenizer)}")
    
    print("\n" + "="*60)
    print("Step 3: 加载模型")
    print("="*60)
    
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
    )
    print(f"  模型: {type(model).__name__}")
    
    print("\n" + "="*60)
    print("Step 4: Resize Token Embeddings")
    print("="*60)
    
    model.resize_token_embeddings(len(tokenizer))
    print(f"  新embedding大小: {model.get_input_embeddings().weight.shape}")
    
    # 初始化前测试
    print("\n" + "="*60)
    print("初始化前的相似度 (随机状态)")
    print("="*60)
    print_bin_similarity_matrix(model, tokenizer)
    
    # 执行初始化
    initialize_tokens_v3(model, tokenizer, coord_tokens, old_vocab_size)
    
    # 初始化后测试
    print("\n" + "="*60)
    print("初始化后的相似度")
    print("="*60)
    print_bin_similarity_matrix(model, tokenizer)
    
    # 测试 <route> vs </route>
    route_id = tokenizer.convert_tokens_to_ids("<route>")
    end_route_id = tokenizer.convert_tokens_to_ids("</route>")
    route_embed = model.get_input_embeddings().weight[route_id]
    end_route_embed = model.get_input_embeddings().weight[end_route_id]
    print(f"\n<route> vs </route>: {cosine_similarity(route_embed, end_route_embed):.6f}")
    
    # 保存
    print("\n" + "="*60)
    print("Step 5: 保存模型和Tokenizer")
    print("="*60)
    
    tokenizer.save_pretrained(new_model_path)
    model.save_pretrained(new_model_path)
    print(f"  保存到: {new_model_path}")
    
    # 验证加载
    print("\n" + "="*60)
    print("Step 6: 验证保存的模型")
    print("="*60)
    
    loaded_tokenizer = transformers.AutoTokenizer.from_pretrained(new_model_path, trust_remote_code=True)
    loaded_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        new_model_path,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
    )
    
    print(f"  加载的vocab大小: {len(loaded_tokenizer)}")
    print(f"  加载的embedding大小: {loaded_model.get_input_embeddings().weight.shape}")
    
    # 验证相似度是否保持
    print("\n  验证相似度保持:")
    for b1, b2 in [(0, 1), (0, 100), (0, 1000)]:
        tid1 = loaded_tokenizer.convert_tokens_to_ids(f"<bin_{b1}>")
        tid2 = loaded_tokenizer.convert_tokens_to_ids(f"<bin_{b2}>")
        e1 = loaded_model.get_input_embeddings().weight[tid1]
        e2 = loaded_model.get_input_embeddings().weight[tid2]
        sim = cosine_similarity(e1, e2)
        print(f"    <bin_{b1}> vs <bin_{b2}>: {sim:.6f}")
    
    print("\n" + "="*60)
    print("全部完成!")
    print("="*60)
    print(f"\n模型保存位置: {new_model_path}")
