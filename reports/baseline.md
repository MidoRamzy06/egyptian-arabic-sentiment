# Step 2 - TF-IDF + logistic regression baseline

## Model selection (validation split, macro F1; best C shown per row)

| features | class_weight | C | n_features | val_macro_f1 |
|---|---|---|---|---|
| char | balanced | 1.000 | 55,052 | 0.451 |
| word+char | balanced | 1.000 | 69,825 | 0.449 |
| word | balanced | 3.000 | 14,773 | 0.433 |
| word+char | none | 10.000 | 69,825 | 0.410 |
| char | none | 10.000 | 55,052 | 0.404 |
| word | none | 30.000 | 14,773 | 0.370 |

Chosen: **char** features, class_weight=**balanced**, C=**1.0**.

## Results

| split | macro F1 | 95% CI | accuracy |
|---|---|---|---|
| validation | 0.451 | 0.424-0.476 | 0.605 |
| test | 0.443 | 0.416-0.468 | 0.595 |

Majority-class reference (always OBJ): macro F1 0.200, accuracy 0.669.

| class (test) | precision | recall | f1 | support |
|---|---|---|---|---|
| POS (positive) | 0.312 | 0.472 | 0.376 | 159 |
| NEG (negative) | 0.377 | 0.494 | 0.428 | 336 |
| NEUTRAL (mixed) | 0.189 | 0.265 | 0.221 | 166 |
| OBJ (objective) | 0.832 | 0.676 | 0.746 | 1,338 |

![confusion matrix](figures/baseline_confusion.png)

## Error analysis (test set)

810 of 1999 test tweets are misclassified. Largest confusions (true -> predicted):

- OBJ -> NEG: 200 (25% of errors)
- OBJ -> POS: 133 (16% of errors)
- OBJ -> NEUTRAL: 101 (12% of errors)
- NEG -> OBJ: 85 (10% of errors)
- NEG -> NEUTRAL: 69 (9% of errors)
- NEUTRAL -> NEG: 61 (8% of errors)

### Strongest features per class (largest coefficients)

`word__` = word/bigram feature, `char__` = character n-gram (shown with its spaces as `·`).

- **NEG**: `char__كذ`, `char__كد`, `char__كذب`, `char__ض·`, `char__وا·`, `char__ذب`, `char__!!·`, `char__!!`, `char__لانق`, `char__قتل`, `char__ين·`, `char__اره`
- **NEUTRAL**: `char__ش·`, `char__سي`, `char__ك·`, `char__اا`, `char__يك`, `char__·وا`, `char__نا`, `char__·مش`, `char__كن`, `char__مش·`, `char__سي·`, `char__ها`
- **OBJ**: `char__:·`, `char__بو`, `char__"·`, `char__-·`, `char__·-`, `char__عمر`, `char__رو·`, `char__ات·`, `char__مرو`, `char__ات`, `char__·"`, `char__·-·`
- **POS**: `char__حب`, `char__شكر`, `char__لله·`, `char__لله`, `char__خلق`, `char__جم`, `char__حبك·`, `char__الله·`, `char__حبك`, `char__·خلق`, `char__لل`, `char__·جميل`

### Performance by slice

| slice | tweets | macro F1 | accuracy |
|---|---|---|---|
| length: 1-8 | 374 | 0.441 | 0.655 |
| length: 9-16 | 812 | 0.441 | 0.671 |
| length: 17-24 | 718 | 0.426 | 0.510 |
| length: 25+ | 95 | 0.334 | 0.347 |
| dialect: has Egyptian marker | 292 | 0.377 | 0.421 |
| dialect: no marker | 1,707 | 0.448 | 0.624 |

Macro F1 inside a slice is noisy (few POS/mixed tweets per slice); read it alongside accuracy.

### Accuracy by model confidence

| model confidence | tweets | accuracy |
|---|---|---|
| (0.0, 0.5] | 1,191 | 0.480 |
| (0.5, 0.7] | 615 | 0.732 |
| (0.7, 0.9] | 187 | 0.866 |
| (0.9, 1.0] | 6 | 0.833 |

### Most confident mistakes (top confusion pairs)

**true OBJ -> predicted NEG**

- (0.80) يوسف الحسيني يفضح كذب قناة الجزيرة ويكشف تمثيل الاخوان
- (0.73) من يمنع الأقباط من التصويت كما يحدث الان لا يحق له بعد ذلك ان يتحدث عن الدين شهوة الاخوان للسلطة قد اعمتهم عن اى اعتبار اخلاقي او ديني
- (0.73) 3 يوليو انجبت 3 توائم طغمة الانقلاب العسكرى قناة العربية الصهيونية اعلام العار فى مصر
- (0.71) يوسف الحسيني بالفيديو يفضح كذب قناة الجزيرة ويكشف تمثيل الاخوان دور الموتي تحت اشراف قناة الجزيرة

**true OBJ -> predicted POS**

- (0.84) الحمد لله الحمد لله الحمد لله 3 3 3 مصطفى حسني
- (0.84) سبحان الله والحمد لله ولا إله إلا الله والله أكبر اذكار غرد بذكر الله ذكر الله تسبيح
- (0.83) اللهم لك الحمد حتى ترضا ولك الحمد إذا رضيت ولك الحمد بعد الرضا اللهم امين شكر
- (0.77) ⚪️الحمدلله ⚪️ ⚪️الحمدلله⚪️ ⚪️الحمدلله ⚪️ ⚪️الحمدلله⚪️ ⚪️الحمدلله ⚪️ ⚪️الحمدلله⚪️ ⚪️الحمدلله ⚪️ ⚪️الحمدلله⚪️ اذكر الله

**true OBJ -> predicted NEUTRAL**

- (0.61) لاأملك إلا كلمتي: أي سياسي لايبدأ مطالبه من ضرورة الدعوة لإنتخابات رئاسية مبكرة ورحيل مرسي ومحاكمته عليه أن يدعو للإفراج عن مبارك فورا
- (0.61) كلام الناس لا بيقدم ولا يأخر كلام الناس عن النيزك مش أكتر !
- (0.60) 2 حتى انت؟ دي إخوانا وفيه كمان إخوانهم لكن بعيد عن الضمير والتنوين هل هناك اخوان شيء آخر؟
- (0.59) فارق ضخم بين تطلع الشعب لحكم قوي والإلتفاف حول اسم بعد كل هذا،وبين ان يظن البعض ان السيسي سيرشح نفسه رئيسا،هو يرى صوره ولكنه لن يفعلها مصر

**true NEG -> predicted OBJ**

- (0.84) ندوة توقيع رواية "نادي السيارات" الليلة السبت السابعة مساء بفرع مكتبة "أ" - داندي مول >> التفاصيل :
- (0.79) شاهد - آخر كلام: "تأشيرة براني" نصابون برخصة حكومية
- (0.78) جمال خيال حقيقه جميل درر حكم أعجبني حكمه بقلمي شوق بوح شعر قصيد رتويت خمس الاف متابع ب 200 ريال 458
- (0.78) هواجس العام الجديد - ثانينا عن مسار الاحتجاج الشعبى والحالة الثورية - عمرو حمزاوي - بوابة الشروق
