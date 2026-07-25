# English Overview

This repository contains the source code and documentation for Amirgh23's **bert-imdb-sentiment-analysis** project. Follow the English sections and commands below for setup and usage.

# BERT Sentiment Analysis on the IMDB Dataset

[فارسی](#نسخه-فارسی) | [English](#english-version)

## English version

This project demonstrates how to fine-tune a pre-trained BERT-family model for binary sentiment classification on the IMDB Large Movie Review Dataset. It includes a reproducible PyTorch training loop, evaluation metrics, a quick CPU-friendly experiment, and a complete Persian report.

### What the project does

- Downloads the official IMDB train and test splits from Hugging Face Datasets.
- Tokenizes reviews with the tokenizer associated with the selected model.
- Fine-tunes a sequence-classification head using AdamW.
- Evaluates accuracy, precision, recall, F1 score, and the confusion matrix.
- Saves machine-readable results to `results.json`.
- Supports both a lightweight BERT model and `google-bert/bert-base-uncased`.

### Repository files

| File | Description |
| --- | --- |
| `bert_imdb.py` | Training and evaluation script |
| `results.json` | Results of the recorded quick experiment |
| `REPORT_FA.md` | Full Persian research and experiment report |
| `requirements.txt` | Python dependencies |

### Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

On Windows:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Quick experiment

The default configuration uses `prajjwal1/bert-tiny` and small deterministic samples so it can run on a CPU:

```bash
python bert_imdb.py
```

Recorded configuration and results:

| Item | Value |
| --- | ---: |
| Training samples | 512 |
| Test samples | 256 |
| Epochs | 1 |
| Batch size | 16 |
| Maximum sequence length | 128 |
| Accuracy | 58.59% |
| Positive-class precision | 66.07% |
| Positive-class recall | 29.84% |
| Positive-class F1 | 41.11% |

These numbers validate the pipeline, not the expected performance of BERT-base on the full dataset. The run used a very small model, 512 training examples, one epoch, and CPU-only PyTorch.

### Full BERT-base run

A GPU with a CUDA-enabled PyTorch installation is strongly recommended:

```bash
python bert_imdb.py \
  --model google-bert/bert-base-uncased \
  --train-size 25000 \
  --test-size 25000 \
  --epochs 3 \
  --batch-size 16 \
  --max-length 256 \
  --output results_bert_base.json
```

For a rigorous experiment, reserve part of the training split for validation and use the official test split only once for final reporting.

### References

- Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://research.google/pubs/bert-pre-training-of-deep-bidirectional-transformers-for-language-understanding/)
- Maas et al., [Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)
- [Hugging Face BERT documentation](https://huggingface.co/docs/transformers/model_doc/bert)

## نسخه فارسی

این پروژه نحوه ریزتنظیم یک مدل ازپیش‌آموزش‌دیده از خانواده BERT را برای تحلیل احساس دودویی نقدهای فیلم دیتاست IMDB نشان می‌دهد. پروژه شامل حلقه آموزش PyTorch، محاسبه معیارهای ارزیابی، یک آزمایش سریع قابل اجرا روی CPU و گزارش کامل فارسی است.

### امکانات پروژه

- دریافت بخش‌های رسمی آموزش و آزمون IMDB؛
- توکن‌سازی نقدها با tokenizer متناظر مدل؛
- ریزتنظیم سر طبقه‌بندی با AdamW؛
- محاسبه Accuracy، Precision، Recall، F1 و ماتریس درهم‌ریختگی؛
- ذخیره نتیجه به‌صورت JSON؛
- امکان استفاده از BERT-tiny برای آزمایش سریع و BERT-base برای اجرای کامل.

### نصب و اجرای سریع

```bash
python -m pip install -r requirements.txt
python bert_imdb.py
```

در اجرای ثبت‌شده، مدل `prajjwal1/bert-tiny` با ۵۱۲ نمونه آموزش و ۲۵۶ نمونه آزمون، پس از یک epoch به دقت ۵۸٫۵۹ درصد رسید. این نتیجه فقط صحت خط لوله را نشان می‌دهد و بیانگر عملکرد BERT-base روی کل دیتاست نیست.

برای مطالعه جزئیات مبانی نظری، روش، تنظیمات و تحلیل نتایج، فایل [`REPORT_FA.md`](REPORT_FA.md) را ببینید.

## License

This project is released under the MIT License.

---

## فارسی

این مخزن شامل کد و مستندات پروژهٔ **bert-imdb-sentiment-analysis** است. برای نصب، اجرا و جزئیات فنی، دستورهای بخش انگلیسی را دنبال کنید.

---

## فارسی — Appendix

این بخش ترجمهٔ فارسی و راهنمای کوتاه این مخزن است. برای نصب، اجرا و جزئیات کامل، ابتدا بخش انگلیسی را بخوانید و دستورهای همان بخش را اجرا کنید.
