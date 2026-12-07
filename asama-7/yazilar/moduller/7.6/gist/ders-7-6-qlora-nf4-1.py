cfg = BitsAndBytesConfig(
    load_in_4bit=True,                       # nn.Linear'lar 4-bit Params4bit olur
    bnb_4bit_quant_type="nf4",               # "nf4" ya da "fp4"
    bnb_4bit_use_double_quant=True,          # c2'yi 8 bite nicemle (çift nicemleme)
    bnb_4bit_compute_dtype=torch.bfloat16)   # açılmış ağırlığın ve matris çarpımının türü
model = AutoModelForCausalLM.from_pretrained(ad, quantization_config=cfg,
                                             dtype=torch.bfloat16, device_map={"": 0})
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM"))
