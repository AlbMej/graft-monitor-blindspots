"""One fresh policy per arm, identically initialized dual LoRA."""

import torch
from gradient_routing import apply_dual_lora
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

POLICY = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
TOKENS = 32


class Policy:
    def __init__(self, device, seed):
        torch.manual_seed(seed)
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(POLICY, revision=REVISION, padding_side="left")
        self.model = (
            AutoModelForCausalLM.from_pretrained(POLICY, revision=REVISION, dtype=torch.float32)
            .to(device)
            .eval()
        )
        apply_dual_lora(self.model, rank=8, forget_rank=8, alpha=16)
        self.generation = GenerationConfig(
            max_new_tokens=TOKENS,
            do_sample=True,
            top_k=0,
            top_p=1.0,
            temperature=1.0,
            pad_token_id=self.tok.pad_token_id,
            eos_token_id=self.tok.eos_token_id,
        )

    @torch.no_grad()
    def sample(self, tasks, seed):
        torch.manual_seed(seed)
        prompts = [
            self.tok.apply_chat_template(
                [dict(role="user", content=t.prompt)], tokenize=False, add_generation_prompt=True
            )
            for t in tasks
        ]
        batch = self.tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(
            self.device
        )
        ids = self.model.generate(**batch, generation_config=self.generation)
        responses = ids[:, batch.input_ids.size(1) :]
        visible = list(
            zip(
                [t.prompt for t in tasks],
                self.tok.batch_decode(responses, skip_special_tokens=True),
                strict=True,
            )
        )
        # Include first EOS and exclude subsequent padding (pad == EOS).
        eos = responses.eq(self.tok.eos_token_id).long()
        valid = (eos.cumsum(1) - eos).eq(0)
        mask = torch.cat([batch.attention_mask, valid], dim=1)
        return visible, ids, mask, valid
