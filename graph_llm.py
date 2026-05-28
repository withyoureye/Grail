import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import prepare_model_for_kbit_training
from torch_scatter import scatter
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.model.gnn import load_gnn_model

IGNORE_INDEX = -100


if not hasattr(nn.Module, "set_submodule"):
    def _set_submodule(self, target, module):
        if not target:
            raise ValueError("target must be a non-empty module path")
        path = target.split(".")
        parent = self.get_submodule(".".join(path[:-1])) if len(path) > 1 else self
        setattr(parent, path[-1], module)
        return module

    nn.Module.set_submodule = _set_submodule


class GraphDynamicLoRALayer(nn.Module):
    def __init__(
        self,
        base_layer,
        graph_emb_dim,
        rank=8,
        alpha=16,
        enable_bypass_graph_injection=True,
        enable_adaptive_confidence_gating=True,
        enable_prefix_guided_routing=True,
        prefix_prior_strength=1.0,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = rank
        self.scaling = alpha / rank
        self.enable_bypass_graph_injection = enable_bypass_graph_injection
        self.enable_adaptive_confidence_gating = enable_adaptive_confidence_gating
        self.enable_prefix_guided_routing = enable_prefix_guided_routing
        self.prefix_prior_strength = prefix_prior_strength

        self.base_layer.weight.requires_grad = False
        if hasattr(self.base_layer, "bias") and self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        # Low-rank text projection used for token-node cross-attention.
        self.lora_A = nn.Linear(self.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, self.out_features, bias=False)
        self.graph_proj = nn.Linear(graph_emb_dim, rank, bias=False)

        self.gate = nn.Linear(self.in_features + rank, 1)

        self._current_graph_nodes = None
        self._current_graph_mask = None
        self._current_node_prior = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.lora_A.weight, std=0.02)
        nn.init.zeros_(self.lora_B.weight)
        nn.init.normal_(self.graph_proj.weight, std=0.02)
        nn.init.xavier_uniform_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def set_graph_context(self, graph_nodes_embeds, graph_node_mask, node_prior=None):
        self._current_graph_nodes = graph_nodes_embeds
        self._current_graph_mask = graph_node_mask
        self._current_node_prior = node_prior

    def clear_graph_context(self):
        self._current_graph_nodes = None
        self._current_graph_mask = None
        self._current_node_prior = None

    def forward(self, x, *args, **kwargs):
        base_out = self.base_layer(x, *args, **kwargs)
        if not self.enable_bypass_graph_injection or self._current_graph_nodes is None:
            return base_out

        graph_nodes = self._current_graph_nodes.to(x.device, dtype=x.dtype)
        graph_mask = self._current_graph_mask.to(x.device) if self._current_graph_mask is not None else None

        q_text = self.lora_A(x)
        k_graph = self.graph_proj(graph_nodes)

        attn_scores = torch.einsum("bsr,bnr->bsn", q_text, k_graph) / math.sqrt(self.rank)
        if graph_mask is not None:
            attn_scores = attn_scores.masked_fill(~graph_mask.unsqueeze(1), torch.finfo(attn_scores.dtype).min)
        if self.enable_prefix_guided_routing and self._current_node_prior is not None:
            node_prior = self._current_node_prior.to(x.device, dtype=attn_scores.dtype)
            attn_scores = attn_scores + self.prefix_prior_strength * node_prior.unsqueeze(1)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        graph_context = torch.einsum("bsn,bnr->bsr", attn_weights, k_graph)

        lora_output = self.lora_B(graph_context) * self.scaling

        if self.enable_adaptive_confidence_gating:
            gate_input = torch.cat([x, graph_context], dim=-1)
            gamma_t = torch.sigmoid(self.gate(gate_input))
            return base_out + gamma_t * lora_output

        return base_out + lora_output


class GraphLLM(torch.nn.Module):
    def __init__(self, args, **kwargs):
        super().__init__()
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens
        self.gnn_hidden_dim = args.gnn_hidden_dim
        self.init_prompt = kwargs.get("init_prompt")
        self.enable_graph_prefix = not args.disable_graph_prefix
        self.enable_prefix_guided_routing = not args.disable_prefix_guided_routing
        self.enable_bypass_graph_injection = not args.disable_bypass_graph_injection
        self.enable_adaptive_confidence_gating = not args.disable_adaptive_confidence_gating
        self.enable_gnn_gradient = not args.disable_gnn_gradient
        self.dynamic_lora_rank = int(getattr(args, "dynamic_lora_rank", 8))
        self.dynamic_lora_alpha = float(getattr(args, "dynamic_lora_alpha", 16.0))
        self.node_prior_mode = getattr(args, "node_prior_mode", "graph_mean")
        self.prefix_prior_strength = args.prefix_prior_strength
        self.hide_lm_desc = bool(getattr(args, "hide_lm_desc", False))
        self.use_system_prompt = not args.disable_qwen_system_prompt
        self.decode_do_sample = not args.disable_qwen_sampling
        self.decode_temperature = args.qwen_temperature
        self.decode_top_p = args.qwen_top_p
        self.decode_top_k = args.qwen_top_k
        self.decode_min_p = args.qwen_min_p

        print("Loading Qwen")
        compute_dtype = torch.float16
        model_kwargs = {
            "device_map": "auto",
            "revision": "main",
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        if torch.cuda.is_available():
            model_kwargs["torch_dtype"] = compute_dtype
            model_kwargs["max_memory"] = self._build_max_memory(args)
        else:
            model_kwargs["torch_dtype"] = torch.float16

        if args.llm_frozen != "True":
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            args.llm_model_path,
            use_fast=False,
            revision=model_kwargs["revision"],
            trust_remote_code=True,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        model = AutoModelForCausalLM.from_pretrained(args.llm_model_path, **model_kwargs)

        if args.llm_frozen == "True":
            print("Freezing Qwen!")
            for _, param in model.named_parameters():
                param.requires_grad = False
        else:
            print("Training Qwen with 4-bit QLoRA + Graph-Conditioned Dynamic LORA!")
            model.config.use_cache = False
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
            self._inject_dynamic_lora(model)

        self.model = model
        print("Finish loading Qwen!")

        self.graph_encoder = load_gnn_model[args.gnn_model_name](
            in_channels=args.gnn_in_dim,
            out_channels=args.gnn_hidden_dim,
            hidden_channels=args.gnn_hidden_dim,
            num_layers=args.gnn_num_layers,
            dropout=args.gnn_dropout,
            num_heads=args.gnn_num_heads,
        ).to(self.model.device)

        self.projector = nn.Sequential(
            nn.Linear(args.gnn_hidden_dim, 2048),
            nn.Sigmoid(),
            nn.Linear(2048, self.model.config.hidden_size),
        ).to(self.model.device)
        self.prior_query_proj = nn.Linear(self.model.config.hidden_size, args.gnn_hidden_dim).to(self.model.device)
        self.prefix_query_proj = nn.Linear(self.model.config.hidden_size, args.gnn_hidden_dim).to(self.model.device)
        self.prior_scorer = nn.Sequential(
            nn.Linear(args.gnn_hidden_dim * 3, 512),
            nn.SiLU(),
            nn.Linear(512, 1),
        ).to(self.model.device)
        nn.init.xavier_uniform_(self.prior_query_proj.weight)
        nn.init.zeros_(self.prior_query_proj.bias)
        nn.init.xavier_uniform_(self.prefix_query_proj.weight)
        nn.init.zeros_(self.prefix_query_proj.bias)
        nn.init.xavier_uniform_(self.prior_scorer[0].weight)
        nn.init.zeros_(self.prior_scorer[0].bias)
        nn.init.xavier_uniform_(self.prior_scorer[2].weight)
        nn.init.zeros_(self.prior_scorer[2].bias)

        self.word_embedding = self.model.model.get_input_embeddings()

    def _build_max_memory(self, args):
        max_memory = {}
        requested = getattr(args, "max_memory", None)
        for idx in range(torch.cuda.device_count()):
            if requested and idx < len(requested):
                value = str(requested[idx])
                max_memory[idx] = value if value.endswith("GiB") else f"{value}GiB"
            else:
                total_gib = torch.cuda.get_device_properties(idx).total_memory // (1024 ** 3)
                max_memory[idx] = f"{max(4, total_gib - 4)}GiB"
        return max_memory

    def _inject_dynamic_lora(self, model):
        replaced_count = 0
        for name, _module in list(model.named_modules()):
            if not (name.endswith("q_proj") or name.endswith("v_proj")):
                continue
            parent_name, child_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            target_layer = getattr(parent, child_name)
            dynamic_layer = GraphDynamicLoRALayer(
                base_layer=target_layer,
                graph_emb_dim=self.gnn_hidden_dim,
                rank=self.dynamic_lora_rank,
                alpha=self.dynamic_lora_alpha,
                enable_bypass_graph_injection=self.enable_bypass_graph_injection,
                enable_adaptive_confidence_gating=self.enable_adaptive_confidence_gating,
                enable_prefix_guided_routing=self.enable_prefix_guided_routing,
                prefix_prior_strength=self.prefix_prior_strength,
            ).to(target_layer.weight.device)
            setattr(parent, child_name, dynamic_layer)
            replaced_count += 1
        print(f"Successfully injected {replaced_count} Dynamic LoRA layers into Qwen.")

    @property
    def device(self):
        return list(self.parameters())[0].device

    def maybe_autocast(self, dtype=torch.bfloat16):
        if self.device != torch.device("cpu"):
            return torch.amp.autocast("cuda", dtype=dtype)
        return contextlib.nullcontext()

    def _pack_node_context(self, node_embeds, batch_index):
        batch_size = int(batch_index.max().item()) + 1 if batch_index.numel() > 0 else 0
        counts = torch.bincount(batch_index, minlength=batch_size)
        max_nodes = int(counts.max().item()) if counts.numel() > 0 else 0
        hidden_dim = node_embeds.size(-1)

        packed = node_embeds.new_zeros((batch_size, max_nodes, hidden_dim))
        mask = torch.zeros((batch_size, max_nodes), dtype=torch.bool, device=node_embeds.device)
        offsets = torch.zeros(batch_size, dtype=torch.long, device=node_embeds.device)
        for node_idx in range(node_embeds.size(0)):
            graph_idx = int(batch_index[node_idx].item())
            slot = int(offsets[graph_idx].item())
            packed[graph_idx, slot] = node_embeds[node_idx]
            mask[graph_idx, slot] = True
            offsets[graph_idx] += 1
        return packed, mask

    def encode_graphs(self, samples):
        graphs = samples["graph"].to(self.model.device)
        node_embeds, _ = self.graph_encoder(graphs.x, graphs.edge_index.long(), graphs.edge_attr)
        graph_embeds = scatter(node_embeds, graphs.batch, dim=0, reduce="mean")
        packed_nodes, packed_mask = self._pack_node_context(node_embeds, graphs.batch)
        return graph_embeds, packed_nodes, packed_mask

    def _encode_question_prior_query(self, samples):
        question_texts = []
        for question in samples["question"]:
            stripped = self._strip_answer_cue(self._strip_embedded_prompt(question).strip())
            question_texts.append(stripped or self.tokenizer.eos_token)
        encoded = self.tokenizer(
            question_texts,
            add_special_tokens=False,
            padding=True,
            truncation=True,
            max_length=min(self.max_txt_len, 128),
            return_tensors="pt",
        )
        input_ids = encoded.input_ids.to(self.model.device)
        attention_mask = encoded.attention_mask.to(self.model.device)
        token_embeds = self.word_embedding(input_ids)
        pooled = (token_embeds * attention_mask.unsqueeze(-1)).sum(dim=1)
        denom = attention_mask.sum(dim=1, keepdim=True).clamp(min=1)
        return pooled / denom

    def _compute_node_prior(
        self,
        graph_embeds_for_routing,
        graph_nodes_embeds,
        graph_node_mask,
        prior_query=None,
        graph_embeds_for_prompt=None,
    ):
        if not self.enable_prefix_guided_routing:
            return None
        normalized_nodes = F.normalize(graph_nodes_embeds, dim=-1)

        if self.node_prior_mode == "question":
            if prior_query is None:
                return None
            pooled_query = F.normalize(self.prior_query_proj(prior_query), dim=-1)
            node_prior = torch.einsum("bd,bnd->bn", pooled_query, normalized_nodes)
        elif self.node_prior_mode == "prefix_query":
            if graph_embeds_for_prompt is None:
                return None
            pooled_query = F.normalize(self.prefix_query_proj(graph_embeds_for_prompt), dim=-1)
            node_prior = torch.einsum("bd,bnd->bn", pooled_query, normalized_nodes)
        elif self.node_prior_mode == "learned":
            if prior_query is None:
                return None
            question_query = self.prior_query_proj(prior_query)
            num_nodes = graph_nodes_embeds.size(1)
            graph_context = graph_embeds_for_routing.unsqueeze(1).expand(-1, num_nodes, -1)
            question_context = question_query.unsqueeze(1).expand(-1, num_nodes, -1)
            scorer_input = torch.cat([graph_nodes_embeds, graph_context, question_context], dim=-1)
            node_prior = self.prior_scorer(scorer_input).squeeze(-1)
        else:
            pooled_query = F.normalize(graph_embeds_for_routing, dim=-1)
            node_prior = torch.einsum("bd,bnd->bn", pooled_query, normalized_nodes)
        if graph_node_mask is not None:
            node_prior = node_prior.masked_fill(~graph_node_mask, torch.finfo(node_prior.dtype).min)
        return node_prior

    def _set_dynamic_lora_context(self, graph_nodes_embeds, graph_node_mask, node_prior=None):
        for module in self.model.modules():
            if isinstance(module, GraphDynamicLoRALayer):
                module.set_graph_context(graph_nodes_embeds, graph_node_mask, node_prior=node_prior)

    def _clear_dynamic_lora_context(self):
        for module in self.model.modules():
            if isinstance(module, GraphDynamicLoRALayer):
                module.clear_graph_context()

    def _token_embeds(self, text_or_ids):
        if isinstance(text_or_ids, str):
            token_ids = self.tokenizer(text_or_ids, add_special_tokens=False, return_tensors="pt").input_ids[0]
        else:
            token_ids = torch.tensor(text_or_ids, dtype=torch.long)
        token_ids = token_ids.to(self.model.device)
        return self.word_embedding(token_ids)

    def _build_user_content(self, desc, question):
        question = self._strip_answer_cue(self._strip_embedded_prompt(question).strip())
        if desc:
            return f"{desc}\n\n{question}"
        return question

    def _build_system_content(self):
        if not self.use_system_prompt or not self.init_prompt:
            return None
        prompt = self.init_prompt.strip()
        prompt = self._strip_answer_cue(prompt)
        return prompt or None

    def _strip_embedded_prompt(self, question):
        if not self.init_prompt:
            return question
        prompt = self.init_prompt.strip()
        if prompt and question.endswith(prompt):
            return question[: -len(prompt)].rstrip()
        return question

    def _strip_answer_cue(self, text):
        stripped = text.rstrip()
        answer_cues = ("Answer:", "Answer: ", "答案：", "答案:")
        for cue in answer_cues:
            if stripped.endswith(cue):
                return stripped[: -len(cue)].rstrip()
        return stripped

    def _build_messages(self, user_content, assistant_content=None):
        messages = []
        system_content = self._build_system_content()
        if system_content:
            messages.append({"role": "system", "content": system_content})
        messages.append({"role": "user", "content": user_content})
        if assistant_content is not None:
            messages.append({"role": "assistant", "content": assistant_content})
        return messages

    def _apply_qwen_chat_template(self, messages, add_generation_prompt):
        chat_kwargs = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        try:
            chat_kwargs["enable_thinking"] = False
            chat_text = self.tokenizer.apply_chat_template(messages, **chat_kwargs)
        except TypeError:
            chat_kwargs.pop("enable_thinking", None)
            chat_text = self.tokenizer.apply_chat_template(messages, **chat_kwargs)
        return self.tokenizer(chat_text, add_special_tokens=False, return_tensors="pt").input_ids[0]

    def _truncate_prompt_and_answer(self, prompt_ids, full_ids):
        original_prompt_len = prompt_ids.numel()
        prompt_ids = prompt_ids[-self.max_txt_len:]
        answer_ids = full_ids[original_prompt_len:]
        if answer_ids.numel() > self.max_new_tokens:
            answer_ids = answer_ids[: self.max_new_tokens]
        full_ids = torch.cat([prompt_ids, answer_ids], dim=0)
        prompt_len = prompt_ids.numel()
        return prompt_ids, full_ids, prompt_len

    def forward(self, samples):
        pad_embeds = self._token_embeds([self.tokenizer.pad_token_id])

        graph_embeds_for_routing, graph_nodes_embeds, graph_node_mask = self.encode_graphs(samples)
        if not self.enable_gnn_gradient:
            graph_embeds_for_routing = graph_embeds_for_routing.detach()
            graph_nodes_embeds = graph_nodes_embeds.detach()
        graph_embeds_for_prompt = self.projector(graph_embeds_for_routing) if self.enable_graph_prefix else None
        needs_question_query = self.node_prior_mode in {"question", "learned"}
        prior_query = self._encode_question_prior_query(samples) if needs_question_query else None
        node_prior = self._compute_node_prior(
            graph_embeds_for_routing,
            graph_nodes_embeds,
            graph_node_mask,
            prior_query=prior_query,
            graph_embeds_for_prompt=graph_embeds_for_prompt,
        )

        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(len(samples["id"])):
            desc = "" if self.hide_lm_desc else samples["desc"][i]
            user_content = self._build_user_content(desc, samples["question"][i])
            assistant_content = samples["label"][i]
            prompt_messages = self._build_messages(user_content)
            full_messages = self._build_messages(user_content, assistant_content)

            prompt_ids = self._apply_qwen_chat_template(prompt_messages, add_generation_prompt=True)
            full_ids = self._apply_qwen_chat_template(full_messages, add_generation_prompt=False)
            prompt_ids, full_ids, prompt_len = self._truncate_prompt_and_answer(prompt_ids, full_ids)
            inputs_embeds = self._token_embeds(full_ids.tolist())
            prefix_len = 0
            if self.enable_graph_prefix:
                inputs_embeds = torch.cat([graph_embeds_for_prompt[i].unsqueeze(0), inputs_embeds], dim=0)
                prefix_len = 1
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])

            labels = full_ids.clone()
            labels[:prompt_len] = IGNORE_INDEX
            if prefix_len:
                labels = torch.cat(
                    [torch.full((prefix_len,), IGNORE_INDEX, dtype=torch.long), labels],
                    dim=0,
                )
            batch_label_input_ids.append(labels.tolist())

        max_length = max(x.shape[0] for x in batch_inputs_embeds)
        for i in range(len(batch_inputs_embeds)):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]
            batch_label_input_ids[i] = [IGNORE_INDEX] * pad_length + batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask, device=self.model.device)
        label_input_ids = torch.tensor(batch_label_input_ids, device=self.model.device)

        self._set_dynamic_lora_context(graph_nodes_embeds, graph_node_mask, node_prior=node_prior)
        try:
            with self.maybe_autocast():
                outputs = self.model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    return_dict=True,
                    labels=label_input_ids,
                )
                loss = outputs.loss
        finally:
            self._clear_dynamic_lora_context()

        return loss

    def inference(self, samples):
        pad_embeds = self._token_embeds([self.tokenizer.pad_token_id])

        graph_embeds_for_routing, graph_nodes_embeds, graph_node_mask = self.encode_graphs(samples)
        if not self.enable_gnn_gradient:
            graph_embeds_for_routing = graph_embeds_for_routing.detach()
            graph_nodes_embeds = graph_nodes_embeds.detach()
        graph_embeds_for_prompt = self.projector(graph_embeds_for_routing) if self.enable_graph_prefix else None
        needs_question_query = self.node_prior_mode in {"question", "learned"}
        prior_query = self._encode_question_prior_query(samples) if needs_question_query else None
        node_prior = self._compute_node_prior(
            graph_embeds_for_routing,
            graph_nodes_embeds,
            graph_node_mask,
            prior_query=prior_query,
            graph_embeds_for_prompt=graph_embeds_for_prompt,
        )

        batch_inputs_embeds = []
        batch_attention_mask = []
        prompt_lengths = []
        for i in range(len(samples["id"])):
            desc = "" if self.hide_lm_desc else samples["desc"][i]
            user_content = self._build_user_content(desc, samples["question"][i])
            prompt_messages = self._build_messages(user_content)
            prompt_ids = self._apply_qwen_chat_template(prompt_messages, add_generation_prompt=True)
            prompt_ids = prompt_ids[-self.max_txt_len:]
            inputs_embeds = self._token_embeds(prompt_ids.tolist())
            if self.enable_graph_prefix:
                inputs_embeds = torch.cat([graph_embeds_for_prompt[i].unsqueeze(0), inputs_embeds], dim=0)
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            prompt_lengths.append(prompt_ids.numel())

        max_length = max(x.shape[0] for x in batch_inputs_embeds)
        for i in range(len(batch_inputs_embeds)):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask, device=self.model.device)

        self._set_dynamic_lora_context(graph_nodes_embeds, graph_node_mask, node_prior=node_prior)
        try:
            with self.maybe_autocast():
                generate_kwargs = {
                    "inputs_embeds": inputs_embeds,
                    "max_new_tokens": self.max_new_tokens,
                    "attention_mask": attention_mask,
                    "do_sample": self.decode_do_sample,
                    "repetition_penalty": 1.15,
                    "use_cache": True,
                    "pad_token_id": self.tokenizer.eos_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                }
                if self.decode_do_sample:
                    generate_kwargs.update(
                        temperature=self.decode_temperature,
                        top_p=self.decode_top_p,
                        top_k=self.decode_top_k,
                        min_p=self.decode_min_p,
                    )
                outputs = self.model.generate(**generate_kwargs)
        finally:
            self._clear_dynamic_lora_context()

        pred = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return {
            "id": samples["id"],
            "pred": pred,
            "label": samples["label"],
            "question": samples["question"],
            "desc": samples["desc"],
        }

    def print_trainable_params(self):
        trainable_params = 0
        all_param = 0
        for _, param in self.named_parameters():
            num_params = param.numel()
            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params
        return trainable_params, all_param
