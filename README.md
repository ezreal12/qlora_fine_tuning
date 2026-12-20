# qlora_fine_tuning

`Qwen/Qwen2.5-1.5B-Instruct` 모델을 QLoRA(4비트 NF4 양자화 + LoRA)로 `mncai/MedGPT-5k-ko` 데이터셋에 파인튜닝하고, 저장한 어댑터를 병합해 텍스트 생성을 테스트하는 예제 스크립트입니다.

Last updated: 2026-12-20

## 주요 내용

- 4비트 NF4 양자화(`BitsAndBytesConfig`)로 베이스 모델 로드
- LoRA 어댑터 학습 (`peft`, `trl.SFTTrainer`)
- 한국어 프롬프트 템플릿으로 `mncai/MedGPT-5k-ko` 데이터 전처리
- 학습한 LoRA 가중치를 베이스 모델에 병합(`merge_and_unload`)해 텍스트 생성 테스트

## 저장소 구조

| 파일 | 설명 |
|---|---|
| `llama3_1b_qlora.py` | 베이스 모델 로드, 데이터 전처리, LoRA 학습, 모델 저장까지 수행하는 스크립트 |
| `llama3_1b_qlora_test.py` | 저장된 LoRA 모델을 로드·병합하고 두 개의 한국어 프롬프트로 생성 결과를 확인하는 스크립트 |
| `requirements.txt` | `datasets`, `bitsandbytes`, `accelerate`, `peft`, `trl` |
| `README.md` | 이 문서 |

## 동작 요약

### `llama3_1b_qlora.py`

1. `Qwen/Qwen2.5-1.5B-Instruct`를 `load_in_4bit=True`, `device_map={"": 0}`으로 로드하고 간단한 샘플 프롬프트(`한국의 아이돌 문화에 대해 알려줘.`)로 텍스트 생성을 실행합니다. (주석 처리된 대안: `meta-llama/Llama-3.2-1B-Instruct`)
2. `mncai/MedGPT-5k-ko` 데이터셋(`split="train"`)을 불러와 `instruction`/`input`/`output`을 프롬프트 템플릿에 맞춰 `text` 컬럼으로 변환하고, `max_length=512`로 토큰화합니다.
3. `BitsAndBytesConfig`로 NF4 이중 양자화(`bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.bfloat16`) 설정을 구성합니다.
4. `LoraConfig`(`r=4`, `lora_alpha=8`, `lora_dropout=0.05`, `target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']`, `bias='none'`, `task_type=TaskType.CAUSAL_LM`)로 `prepare_model_for_kbit_training` → `get_peft_model`을 적용합니다.
5. `TrainingArguments`(`per_device_train_batch_size=2`, `gradient_accumulation_steps=4`, `warmup_steps=1`, `max_steps=1000`, `learning_rate=2e-4`, `bf16=False`, `output_dir="outputs"`, `optim="paged_adamw_8bit"`, `logging_steps=50`, `save_total_limit=3`)로 `SFTTrainer` 학습을 실행합니다.
6. 학습 결과를 `FINETUNED_MODEL = "Qwen2.5-1.5B-Instruct"` 경로에 `trainer.model.save_pretrained(...)`로 저장합니다.

### `llama3_1b_qlora_test.py`

1. `FINETUNED_MODEL = "Qwen2.5-1.5B-Instruct_real"`에서 `PeftConfig`를 읽어 베이스 모델을 4비트로 로드합니다.
2. `PeftModel.from_pretrained(...)` 후 `merge_and_unload()`로 어댑터를 베이스 모델에 병합합니다.
3. `pipeline("text-generation", ..., max_new_tokens=256)`으로 두 개의 한국어 의료 관련 프롬프트에 대한 응답을 출력합니다.

## 실행 방법

```bash
pip install -r requirements.txt
# Hugging Face 로그인 (스크립트 첫 줄 주석 참고)
huggingface-cli login
python llama3_1b_qlora.py
python llama3_1b_qlora_test.py
```

- `requirements.txt`에는 `datasets`, `bitsandbytes`, `accelerate`, `peft`, `trl`만 있으므로, 스크립트가 import하는 `torch`, `transformers`, `pandas`는 별도로 설치되어 있어야 합니다.
- 모델·데이터셋은 Hugging Face에서 받으며 `./model`, `./load_dataset` 캐시 디렉터리를 사용합니다.

## 요구사항 및 주의사항

- `bitsandbytes` 4비트 양자화와 `device_map={"": 0}`를 사용하므로 CUDA GPU(0번 장치) 환경이 필요합니다. `bnb_4bit_compute_dtype=torch.bfloat16`을 사용하므로 bfloat16 지원 여부를 확인해야 하며, 학습 설정의 `bf16`은 `False`입니다.
- 파일 이름은 `llama3_1b_qlora.py`이지만 실제 기본 모델은 `Qwen/Qwen2.5-1.5B-Instruct`입니다. Llama 모델은 주석으로만 남아 있습니다.
- 학습 스크립트는 `Qwen2.5-1.5B-Instruct`에 저장하지만 테스트 스크립트는 `Qwen2.5-1.5B-Instruct_real`을 로드하므로, 실행 전에 두 경로를 일치시켜야 합니다.
- `llama3_1b_qlora_test.py` 첫 줄 주석에 Hugging Face 토큰으로 보이는 값이 하드코딩되어 있습니다. 저장소에 포함된 토큰은 제거하고 재발급하는 것이 안전합니다.
- 저장소에 별도 라이선스 파일은 포함되어 있지 않습니다.
