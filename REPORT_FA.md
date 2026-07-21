# گزارش استفاده از BERT برای تحلیل احساس دیتاست IMDB

## چکیده

هدف، طبقه‌بندی دودویی نقدهای انگلیسی فیلم به دو کلاس منفی (`0`) و مثبت (`1`) است. راه استاندارد، افزودن یک سرِ طبقه‌بندی به BERT ازپیش‌آموزش‌دیده و ریزتنظیم همهٔ وزن‌ها با داده‌های برچسب‌دار IMDB است. برای ارائهٔ نتیجهٔ واقعاً اجراشده در محیط حاضر، آزمایش سریع با `prajjwal1/bert-tiny`، ۵۱۲ نمونهٔ آموزش و ۲۵۶ نمونهٔ آزمون اجرا شد. دقت حاصل **58.59%** بود. این نتیجه اثبات می‌کند خط لوله درست اجرا می‌شود، اما معیار کارایی BERT-base روی کل دیتاست نیست؛ حجم نمونه، یک epoch و مدل بسیار کوچک عمداً برای امکان اجرای CPU محدود شده‌اند.

## مبانی و داده‌ها

BERT یک رمزگذار Transformer دوطرفه است: نمایش هر واژه با توجه هم‌زمان به متن چپ و راست ساخته می‌شود. در مرحلهٔ پیش‌آموزش، مدل الگوهای عمومی زبان را از متن بدون برچسب می‌آموزد و سپس با یک لایهٔ خروجی کوچک برای کار پایین‌دستی ریزتنظیم می‌شود. مقالهٔ اصلی تصریح می‌کند که BERT با افزودن تنها یک لایهٔ خروجی برای طیف وسیعی از وظایف قابل ریزتنظیم است [1].

دیتاست Large Movie Review شامل ۲۵٬۰۰۰ نقد برای آموزش و ۲۵٬۰۰۰ نقد مستقل برای آزمون است [2]. هر split متوازن است: ۱۲٬۵۰۰ مثبت و ۱۲٬۵۰۰ منفی. split آزمون نباید در آموزش یا انتخاب وزن‌ها وارد شود.

در طبقه‌بندی، متن با tokenizer مخصوص مدل به WordPieceها تبدیل می‌شود. توکن ویژهٔ `[CLS]` در آغاز، attention mask و padding پویا به batch اضافه می‌شوند. دنباله‌های بلندتر از `max_length` بریده می‌شوند. خروجی تجمیع‌شدهٔ BERT وارد یک لایهٔ خطی با دو logit می‌شود و با cross-entropy آموزش می‌بیند. مستندات رسمی `BertForSequenceClassification` نیز این ساختارِ «لایهٔ طبقه‌بندی روی pooled output» را توضیح می‌دهد [3].

## روش پیاده‌سازی

فایل `bert_imdb.py` مراحل زیر را انجام می‌دهد:

1. دریافت splitهای رسمی `stanfordnlp/imdb`؛
2. shuffle قطعی با seed برابر ۴۲ و نمونه‌گیری، بدون اختلاط train/test؛
3. tokenization، truncation و padding پویا؛
4. بارگذاری وزن‌های ازپیش‌آموزش‌دیده و ساخت سر دودویی؛
5. ریزتنظیم با AdamW؛
6. inference بدون گرادیان روی test و محاسبهٔ Accuracy، Precision، Recall، F1 و ماتریس درهم‌ریختگی؛
7. ذخیرهٔ نتیجهٔ ماشین‌خوان در `results.json`.

این همان اجزایی است که در API سطح‌بالای Trainer نیز استفاده می‌شوند؛ مستندات رسمی می‌گوید Trainer batching، shuffle، padding، forward، loss، backpropagation و به‌روزرسانی وزن‌ها را مدیریت می‌کند [4]. در این پروژه حلقهٔ PyTorch صریح نوشته شده تا جریان آموزش آموزشی و قابل مشاهده باشد.

## تنظیمات و نتیجهٔ اجرای واقعی

محیط اجرا: Python 3.13.1، PyTorch 2.10.0 CPU-only. سیستم GTX 1660 Ti داشت، ولی build نصب‌شدهٔ PyTorch از CUDA پشتیبانی نمی‌کرد؛ بنابراین اجرا روی CPU انجام شد.

| تنظیم/معیار | مقدار |
|---|---:|
| مدل | `prajjwal1/bert-tiny` |
| نمونه‌های آموزش / آزمون | 512 / 256 |
| epoch / batch size | 1 / 16 |
| بیشینه طول / learning rate | 128 / 2e-5 |
| میانگین loss آموزش | 0.6875 |
| Accuracy | **0.5859** |
| Precision کلاس مثبت | 0.6607 |
| Recall کلاس مثبت | 0.2984 |
| F1 کلاس مثبت | 0.4111 |
| زمان کل (شامل دانلود اولیه) | 534.66 ثانیه |

ماتریس درهم‌ریختگی (سطر=واقعی، ستون=پیش‌بینی؛ ترتیب منفی، مثبت):

```text
[[113, 19],
 [ 87, 37]]
```

مدل در این اجرای کوچک به سمت کلاس منفی متمایل شده و ۸۷ نمونهٔ مثبت را منفی تشخیص داده است؛ recall پایین کلاس مثبت نیز همین موضوع را نشان می‌دهد. دقت 58.59% فقط 8.59 واحد درصد بالاتر از حد تصادفیِ دیتاست متوازن است. علت اصلی، ریزتنظیم بسیار محدود (فقط ۵۱۲ نمونه و یک epoch) و ظرفیت کم BERT-tiny است. نتیجه را نباید به‌عنوان عملکرد مورد انتظار BERT-base گزارش کرد.

## اجرای آزمایش کامل پیشنهادی

پس از نصب وابستگی‌ها، از داخل پوشهٔ `outputs`:

```bash
python -m pip install -r requirements.txt
python bert_imdb.py
```

برای نتیجهٔ جدی‌تر با BERT-base و کل splitهای رسمی (ترجیحاً CUDA و با validation جداشده از train):

```bash
python bert_imdb.py --model google-bert/bert-base-uncased \
  --train-size 25000 --test-size 25000 --epochs 3 \
  --batch-size 16 --max-length 256 --output results_bert_base.json
```

برای انتخاب epoch و learning rate باید بخشی از train به validation تبدیل شود و test فقط یک بار برای گزارش نهایی مصرف شود. پیشنهاد معمول، learning rate بین `2e-5` تا `5e-5`، ۲ تا ۴ epoch، ذخیرهٔ بهترین checkpoint بر اساس validation F1 و استفاده از mixed precision روی GPU است. برای نقدهای طولانی‌تر، افزایش `max_length` پوشش متن را بهتر می‌کند ولی هزینهٔ attention تقریباً با مربع طول رشد می‌کند.

## جمع‌بندی

یادگیری انتقالی باعث می‌شود دانش زبانی BERT به‌جای آموزش مدل از صفر استفاده شود. پیاده‌سازی حاضر کامل، بازتولیدپذیر و قابل ارتقا از آزمایش سریع به BERT-base است. اجرای ثبت‌شده صحت خط لوله را نشان داد، ولی برای مقایسهٔ علمی باید BERT-base روی کل داده، validation مستقل، چند seed و گزارش میانگین و انحراف معیار اجرا شود.

## منابع

1. Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, Google Research / NAACL 2019: https://research.google/pubs/bert-pre-training-of-deep-bidirectional-transformers-for-language-understanding/
2. Maas et al., *Learning Word Vectors for Sentiment Analysis*, Large Movie Review Dataset: https://ai.stanford.edu/~amaas/data/sentiment/
3. Hugging Face, BERT model documentation: https://huggingface.co/docs/transformers/model_doc/bert
4. Hugging Face, Trainer documentation: https://huggingface.co/docs/transformers/en/trainer
