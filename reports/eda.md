# ASTD exploratory data analysis

## 1. Size and cleaning

- Raw tweets: **10,006**; after cleaning: **9,993**
- Rows dropped: duplicate_in_train: 7, overlaps_test: 6

## 2. Class distribution

| label | train | validation | test | total | share % |
|---|---|---|---|---|---|
| POS (positive) | 480 | 159 | 159 | 798 | 8.0 |
| NEG (negative) | 1,011 | 336 | 336 | 1,683 | 16.8 |
| NEUTRAL (mixed) | 500 | 166 | 166 | 832 | 8.3 |
| OBJ (objective) | 4,006 | 1,336 | 1,338 | 6,680 | 66.8 |

Majority-class baseline (always OBJ): accuracy 66.8%, macro F1 20.0%.

![class distribution](figures/class_distribution.png)

## 3. Tweet length (after cleaning)

| label | tokens mean | tokens median | tokens p95 | tokens max | chars mean | chars max |
|---|---|---|---|---|---|---|
| POS | 14.0 | 14.0 | 24.0 | 28.0 | 76.6 | 140.0 |
| NEG | 16.4 | 17.0 | 25.0 | 29.0 | 92.2 | 143.0 |
| NEUTRAL | 18.2 | 19.0 | 26.0 | 29.0 | 101.4 | 140.0 |
| OBJ | 13.7 | 14.0 | 23.0 | 30.0 | 77.3 | 172.0 |

99th percentile overall: 27 word tokens. Arabic subword tokenizers typically produce 1.3-1.8 pieces per word, so a transformer max length of 64-128 subwords covers almost every tweet (checked against the real tokenizer in Step 3).

![length by class](figures/length_by_class.png)

## 4. What's in the raw text (% of tweets per class)

| % of tweets containing | POS | NEG | NEUTRAL | OBJ |
|---|---|---|---|---|
| URL | 0.0 | 0.0 | 0.0 | 0.0 |
| mention | 0.0 | 0.0 | 0.0 | 0.0 |
| hashtag | 51.6 | 38.3 | 38.7 | 53.0 |
| retweet (RT) | 0.0 | 0.0 | 0.0 | 0.0 |
| emoji | 3.0 | 0.3 | 0.7 | 1.2 |
| Latin letters | 0.0 | 0.0 | 0.0 | 0.0 |
| digits | 10.7 | 13.0 | 13.5 | 23.9 |
| elongation (3+ repeats) | 4.4 | 3.5 | 4.3 | 4.3 |
| diacritics | 12.4 | 6.1 | 9.0 | 9.0 |

Most common emoji per class:

- **POS**: ♡×10 ☆×8 😍×6 😘×2 ☺×2 😳×2 😌×1 😔×1
- **NEG**: 😂×4 ☺×2 😆×1
- **NEUTRAL**: ☺×2 😂×2 😣×1 ☇×1 😜×1 😥×1
- **OBJ**: 😂×22 ♡×21 ⚪×16 ☆×11 😍×9 ☺×5 😉×3 ✨×3

## 5. Is it really Egyptian dialect?

Share of tweets with at least one common Egyptian function word (احنا, ازاي, اللي, اوي, ايه, بتاع, بس, بقي, حاجه, دا, دلوقتي, ده, دي, عاوز, عايز, عشان, علشان, فين, كدا, كده, ليه, مش, مفيش): **13.7%** overall; by class: POS 13%, NEG 21%, NEUTRAL 24%, OBJ 11%.

## 6. Vocabulary sparsity

| text form | train vocab | hapax (freq 1) | test OOV token % |
|---|---|---|---|
| light clean only | 26,273 | 17,386 | 20.7 |
| + orthographic normalization | 24,456 | 15,843 | 18.8 |

## 7. Most distinctive words per class (train, log-odds with Dirichlet prior)

- **POS (positive)**: الله (77)، خلق (19)، جميل (20)، لله (18)، الحمد (13)، احبك (10)، تحيه (10)، شكرا (11)، امي (8)، عظيم (7)، اجمل (8)، افضل (9)، القران (7)، العالمي (7)، لغه (6)
- **NEG (negative)**: الانقلاب (61)، الاخوان (95)، كذب (18)، او (67)، جريمه (18)، اعلام (15)، العار (14)، مرسي (72)، الاعلام (17)، يحدث (12)، حرامي (11)، دستور (15)، كده (24)، ضد (33)، دين (9)
- **NEUTRAL (mixed)**: انتخبوا (25)، العرص (25)، السيسي (38)، مرسي (56)، رييسي (14)، سانتخب (11)، الثوره (35)، صح (9)، مش (42)، الرييس (24)، مبارك (22)، خليك (6)، رافضين (5)، تماما (8)، بلاش (5)
- **OBJ (objective)**: عمرو (145)، شاهد (139)، اخر (158)، الساده (135)، المحترمون (127)، د (128)، كلام (148)، حمزاوي (95)، غرد (97)، ب (112)، متابع (76)، السعوديه (96)، الشروق (65)، الرياض (60)، الان (138)

## 8. Random examples (train, cleaned text)

**POS (positive)**

- قطر ترفض تسليم 28 شخصا من قيادات الإخوان المسلمين ما أجملها من تهمة وما أعظمه من موقف شكرا..
- جوول زماالك دومينيك
- أفضل لاعب يالعالم يرد على المشككين بهدف آخر من ماركة رونالدو و يعلن نفسه من الشهر الرابع أقوى المرشحين للكرة الذهبية
- خلق جميل عندما يفضح احد الاصدقاء اسرارك ولا تقوم انت بالمثل

**NEG (negative)**

- انتخبوا العرص الببلاوي القاتل اعترف رسميا بانقلاب العسكر على الرئيس مرسي
- قصة حدثت لي في مطار القاهرة أثناء عودتي من مكة بعد تصويري لبرنامج "باسمك نحيا" وكان عن أسماء الله الحسني - وكانت
- شاهد - آخر كلام: تعديل مشروع قانون عزل الفلول
- طارق الزمر: فتاوى برهامي تروج لاغتصاب الأمة أو السلطة

**NEUTRAL (mixed)**

- لماذا أراك على كل شيء كأنك في الأرض كل البشر كأنك درب بغير انتهاء وأني خلقت لهذاالسفر إذاكنت أهرب منك إليك فقولي بربك أين الم..
- رحم الله شهداء الواجب الوطنى على حدودنا، وادعو لجنازة شعبية حاشدة ضد الارهاب والطائفية الدم المصرى حرام
- انتخاب مرسي بالقطع ليس سبة ولدى اصدقاء لا اشك في ثوريتهم انتخبوه لكني ببساطة لم انتخبه وقاطعت وان كان هو الان الرئيس الشرعي
- صباحى مشكلتك مش مع السيسى دى مع الشعب لأن السيسى لو مكنش اترشح كان شفيق هيترشح ولو مكنش شفيق هيبقى موافى وسقوطك مضمون فى كل الأحوال

**OBJ (objective)**

- استراحة من المجال الافتراضي
- خفضوا الأسعار شويتين عشان نجيب بدل الخروف إتنين
- سري
- غير خبر غلق 80% مصانع حكومية و 400 مصنع قطاع خاص
