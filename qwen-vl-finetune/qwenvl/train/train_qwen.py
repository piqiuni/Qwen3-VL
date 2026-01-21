# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
import transformers
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,  
    Qwen3VLMoeForConditionalGeneration
)

from qwenvl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast
from qwenvl.modeling_qwen2_5_vl import Qwen2_5_VLCausalLMOutputWithPast

from transformers.cache_utils import Cache
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, is_torchdynamo_compiling
from typing import Any, Callable, Optional, Union

# torch.autograd.set_detect_anomaly(True)



def debug_batch_diagnosis(labels, logits, input_ids, batch_size, seq_len, tokenizer_path="/home/ldl/geo_vla/Qwen3-VL-4B-Instruct"):
    """
    调试批次诊断函数，打印有效标签、坏样本、好样本以及预测输出。
    """
    # 计算有效标签数（非-100的个数）
    valid_counts = (labels != -100).sum(dim=1)
    
    # 定义“坏数据”阈值：有效 label 少于 10 个（通常意味着没有学到任何坐标）
    bad_indices = torch.where(valid_counts < 10)[0]
    good_indices = torch.where(valid_counts >= 10)[0]
    
    print(f"\n[Batch Diagnosis] Rank: {torch.distributed.get_rank() if torch.distributed.is_initialized() else 0} | SeqLen: {seq_len}")
    print(f"Stats: {len(good_indices)} GOOD / {len(bad_indices)} BAD samples.")

    try:
        # 尝试加载 tokenizer
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    except:
        tokenizer = None

    # 1. 打印坏数据详情 (Bad Samples)
    if len(bad_indices) > 0 and False:
        print(f">>> ⚠️ Found {len(bad_indices)} BAD samples (Labels < 10):")
        for idx in bad_indices[:2]:  # 最多打印 2 个坏样本，防刷屏
            print(f" -- [Bad Sample {idx.item()}] Valid Labels: {valid_counts[idx].item()} | Total Len: {len(input_ids[idx])}")
            if tokenizer:
                input_text = tokenizer.decode(input_ids[idx], skip_special_tokens=False)
                print(f"    Input Preview: {input_text[:200]} ... {input_text[-100:]}")
            else:
                print(f"    Input IDs (Head): {input_ids[idx][:20].tolist()}...")
    
    # 2. 打印好数据概览 (Good Samples)
    if len(good_indices) > 0 and False:
        print(f">>> ✅ Found {len(good_indices)} GOOD samples:")
        idx = good_indices[0]
        print(f" -- [Good Sample {idx.item()}] Valid Labels: {valid_counts[idx].item()} | Total Len: {len(input_ids[idx])}")
        
        if tokenizer:
            input_text = tokenizer.decode(input_ids[idx], skip_special_tokens=False)
            print(f"    Input Preview: {input_ids[idx]}")
            print(f"    Input Preview: {labels}")
            print(f"    Input Preview: {input_text}")
        else:
            print(f"    Input IDs (Head): {input_ids[idx][:20].tolist()}...")
    
    # 打印输出结果token及其解码文本
    # print(f"logits shape: {logits.shape}, value: {logits}")
    if logits is not None:
        predicted_ids = torch.argmax(logits, dim=-1)
        for i in range(min(batch_size, 2)):  # 最多打印前2个样本，避免刷屏
            # 只打印labels != -100的部分
            valid_mask = (labels[i] != -100)
            predicted_valid = predicted_ids[i][valid_mask]
            predicted_text = tokenizer.decode(predicted_valid, skip_special_tokens=False) if tokenizer else "No tokenizer"
            # print(f"    Predicted Tokens (Valid IDs): {predicted_valid.tolist()}")
            print(f"    Predicted Text (Valid): {predicted_text}")
            
            input_valid = input_ids[i][valid_mask]
            input_text = tokenizer.decode(input_valid, skip_special_tokens=False) if tokenizer else "No tokenizer"
            print(f"    Input Text (Valid): {input_text}")

class NewQwen3VLForConditionalGeneration(Qwen3VLForConditionalGeneration):
    # @check_model_inputs
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, Qwen3VLCausalLMOutputWithPast]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.

        Example:
            TODO: Add example
        """
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]

        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        
        # === Enhanced Diagnosis: Non-breaking ===
        if labels is not None:
            debug = False
            if debug:
                
                batch_size = labels.shape[0]
                seq_len = labels.shape[1]
                tokenizer_path = "/home/ldl/geo_vla/Qwen3-VL-4B-Instruct"
                debug_batch_diagnosis(labels, logits, input_ids, batch_size, seq_len, tokenizer_path)
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size)

        return Qwen3VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            rope_deltas=outputs.rope_deltas,
        )

class NewQwen2_5_VLForConditionalGeneration(Qwen2_5_VLForConditionalGeneration):
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, Qwen2_5_VLCausalLMOutputWithPast]:
        

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]

        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            debug = True
            if debug:
                batch_size = input_ids.shape[0] if input_ids is not None else 0
                seq_len = input_ids.shape[1] if input_ids is not None else 0
                tokenizer_path = "/home/ldl/geo_vla/Qwen2.5-VL-7B-Instruct_coord_tokens"
                debug_batch_diagnosis(labels, logits, input_ids, batch_size, seq_len, tokenizer_path)
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )

        return Qwen2_5_VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
        )

# from qwenvl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration

from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoProcessor, Trainer

local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def set_model(model_args, model):
    if model_args.tune_mm_vision:
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_mlp:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False

    if model_args.tune_mm_llm:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
    else:
        for n, p in model.language_model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False


import torch
def initialize_new_tokens_with_average(model, tokenizer, new_tokens, reference_tokens=None):
    """
    使用现有token的embedding平均值作为新token的初始embedding。
    这种方法可以让新token继承现有token的语义信息。
    
    Args:
        model: 模型
        tokenizer: tokenizer
        new_tokens: 新token列表
        reference_tokens: 用来计算平均值的reference token列表，默认为常用token
    """
    if reference_tokens is None:
        # 默认使用常见的token来计算平均值
        reference_tokens = ["the", "is", "a", "and", "to", "of", "in", "that", "it", "with"]
    
    embedding_layer = model.get_input_embeddings()
    with torch.no_grad():
        embedding_weights = embedding_layer.weight
        
        # 获取reference token的ID
        ref_token_ids = []
        for token in reference_tokens:
            try:
                token_id = tokenizer.convert_tokens_to_ids(token)
                if token_id != tokenizer.unk_token_id:  # 避免UNK token
                    ref_token_ids.append(token_id)
            except:
                continue
        
        if not ref_token_ids:
            print("⚠️ No valid reference tokens found, skipping average initialization")
            return
        
        # 计算reference tokens的embedding平均值
        ref_embeddings = embedding_weights[ref_token_ids]
        avg_embedding = ref_embeddings.mean(dim=0)
        
        print(f"📊 Average Embedding Stats -> Mean: {avg_embedding.mean().item():.6f}, Std: {avg_embedding.std().item():.6f}")
        
        # 获取新token的ID并初始化
        new_token_ids = tokenizer.convert_tokens_to_ids(new_tokens)
        
        print(f"🔧 Initializing {len(new_token_ids)} tokens using average embedding from {len(ref_token_ids)} reference tokens...")
        
        for idx in new_token_ids:
            embedding_weights[idx] = avg_embedding.clone()
    
    print("✅ Average Embedding Initialization Complete.")


def initialize_new_tokens_with_distribution(model, tokenizer, new_tokens):
    """
    使用这一策略可以避免均值初始化导致的 Norm 塌缩问题。
    通过计算原有 Embedding 的均值和标准差，对新 Token 进行高斯抽样。
    """
    # 1. 获取 Embedding 权重矩阵
    embedding_q = model.get_input_embeddings()
    with torch.no_grad():
        original_weights = embedding_q.weight
        
        # ⚠️ 为了统计准确，我们只采样前 10000 个 Token (避开刚才 resize 出来的未初始化区域)
        # 或者使用 tokenizer.vocab_size (原始大小)
        # 这样能保证我们学到的是“成熟”权重的分布
        sample_weights = original_weights[:10000] 
        
        # 2. 计算全局统计量 (Scalar Mean & Std)
        # 我们假设所有维度的分布是相似的，计算整个矩阵的均值和标准差
        mu = sample_weights.mean().item()
        sigma = sample_weights.std().item()
        
        print(f"📊 Original Embeddings Stats -> Mean: {mu:.6f}, Std: {sigma:.6f}")
        
        # 3. 获取新 Token 的 ID
        new_token_ids = tokenizer.convert_tokens_to_ids(new_tokens)
        
        # 4. 执行分布采样初始化
        hidden_size = original_weights.shape[1]
        
        print(f"🔧 Re-initializing {len(new_token_ids)} tokens using Gaussian Sampling...")
        
        for idx in new_token_ids:
            # 从 N(mu, sigma) 中采样，生成一个 (hidden_size, ) 的向量
            # 这样生成的向量，其 L2 Norm 的期望值 = sqrt(d) * sigma，与原模型一致
            new_vec = torch.normal(mean=mu, std=sigma, size=(hidden_size,), 
                                   device=original_weights.device, 
                                   dtype=original_weights.dtype)
            
            # 赋值回去
            original_weights[idx] = new_vec
    print("✅ Distribution Initialization Complete.")


def train(attn_implementation="flash_attention_2"):
    global local_rank
    

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    
    # temp_tokenizer = transformers.AutoTokenizer.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    # new_tokens = ["<loc>", "</loc>", "<path>", "</path>"]
    # num_added_tokens = temp_tokenizer.add_special_tokens({'additional_special_tokens': new_tokens})
    # print(f"✅ Added {num_added_tokens} new tokens: {new_tokens}")
    # new_tokenizer_path = os.path.join(model_args.model_name_or_path, "tokenizer_with_special_tokens")
    # temp_tokenizer.save_pretrained(new_tokenizer_path)
    
    


    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    if "qwen3" in model_args.model_name_or_path.lower() and "a" in Path(model_args.model_name_or_path.rstrip("/")).name.lower():
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen3" in model_args.model_name_or_path.lower():
        # model = Qwen3VLForConditionalGeneration.from_pretrained(
        model = NewQwen3VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen2.5" in model_args.model_name_or_path.lower():
        # model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model = NewQwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else torch.float16),
        )
        data_args.model_type = "qwen2.5vl"
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2vl"
    model: Qwen3VLForConditionalGeneration
    print(f'the initlized model is {model_args.model_name_or_path} the class is {model.__class__.__name__}')
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
    )

    if data_args.data_flatten or data_args.data_packing:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        # new_tokenizer_path, 
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
    )

    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        print("LoRA enabled")

        for p in model.parameters():
            p.requires_grad = False

        lora_config = LoraConfig(
            r=training_args.lora_r or 64,
            lora_alpha=training_args.lora_alpha or 128,
            lora_dropout=training_args.lora_dropout or 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Qwen 的 attention 线性层
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
    else:
        set_model(model_args, model)

        if torch.distributed.get_rank() == 0:
            pass
            # model.visual.print_trainable_parameters()
            # model.model.print_trainable_parameters()
    
    
    # model.resize_token_embeddings(len(tokenizer))
    
    # ------------------------------------------------------------------
    # 聪明的一步：初始化新 Token 的权重
    # 默认情况下，新 Token 的 Embedding 是随机初始化的。
    # 为了让训练更稳定，可以用已有的 Token 权重来初始化它们
    # initialize_new_tokens_with_distribution(model, tokenizer, new_tokens)
    # initialize_new_tokens_with_average(model, tokenizer, new_tokens)
    
    
    data_module = make_supervised_data_module(processor, data_args=data_args)
    trainer = Trainer(
        model=model, processing_class=tokenizer, args=training_args, **data_module
    )

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    
    processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train(attn_implementation="flash_attention_2")
