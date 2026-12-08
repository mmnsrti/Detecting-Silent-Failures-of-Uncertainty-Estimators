# Documentation Index (`docs/`)

این پوشه شامل تمامی گزارش‌های علمی، ممیزی‌ها، راهنماهای تحویل دانشگاهی، مستندات فنی و فایل‌های PDF تمرین‌های درس **شناسایی الگو (Pattern Recognition)** است.

---

## 1. Revised Course Assignment Reports (`docs/pr/` — Final PDFs)

| Step | Report File | Corresponding Executed Notebook |
|---|---|---|
| **Step 1** | [Step_1_Pattern_Recognition_Revised.pdf](pr/Step_1_Pattern_Recognition_Revised.pdf) | [01_prepare_uncertainty_features.ipynb](../notebooks/uncertainty_pr/01_prepare_uncertainty_features.ipynb) |
| **Step 2** | [Step_2_Pattern_Recognition_Revised.pdf](pr/Step_2_Pattern_Recognition_Revised.pdf) | [02_statistics_and_normalization.ipynb](../notebooks/uncertainty_pr/02_statistics_and_normalization.ipynb) |
| **Step 3** | [Step_3_Pattern_Recognition_Revised.pdf](pr/Step_3_Pattern_Recognition_Revised.pdf) | [03_uncertainty_classification.ipynb](../notebooks/uncertainty_pr/03_uncertainty_classification.ipynb) |
| **Step 4** | [Step_4_Pattern_Recognition_Revised.pdf](pr/Step_4_Pattern_Recognition_Revised.pdf) | [04_model_evaluation_and_comparison.ipynb](../notebooks/uncertainty_pr/04_model_evaluation_and_comparison.ipynb) |

---

## 2. Submission, Audit & Release Documentation

- [academic_submission_guide.md](academic_submission_guide.md) — راهنمای گام‌به‌گام بررسی و ارزیابی دانشگاهی
- [assignment_compliance_checklist.md](assignment_compliance_checklist.md) — چک‌لیست تطبیق کامل با تمرین‌های `01–05` و جلسه ۷
- [final_pr_audit_report.md](final_pr_audit_report.md) — گزارش ممیزی ۹-موردی (بازمحاسبه مستقل متریک‌ها، رفع نشت ابرپارامتر، تفکیک پوشش، بوت‌استرپ جفتی)
- [experiment_index.md](experiment_index.md) — فهرست کامل دیتاست‌ها، نوت‌بوک‌ها، اسکریپت‌ها، خروجی‌ها و تست‌ها
- [release_v1.0.0.md](release_v1.0.0.md) — یادداشت‌های انتشار `v1.0.0-pr-course-submission`
- [progress_and_decisions.md](progress_and_decisions.md) — تاریخچه تصمیمات معماری و نقاط عطف پروژه

---

## 3. Experiment, Extraction & Data Audit Reports

- [uncertainty_pr_report.md](uncertainty_pr_report.md) — خلاصه نتایج طبقه‌بندی خطای LLM روی `dev1000`
- [dev1000_data_audit.md](dev1000_data_audit.md) — ممیزی داده، کنترل ضدنشت و تحلیل موارد لبه‌ای `dev1000`
- [qwen3_4b_dev1000_report.md](qwen3_4b_dev1000_report.md) — گزارش اجرای استخراج ویژگی `1,000` نمونه روی `2 × Tesla T4`
- [silent_failure_protocol.md](silent_failure_protocol.md) — پروتکل تعریف خطاهای خاموش و جلوگیری از نشت هدف
- [pilot_audit.md](pilot_audit.md) — ممیزی آزمایش پایلوت `40`-سؤالی
- [qwen3_4b_pilot_methodology.md](qwen3_4b_pilot_methodology.md) و [qwen3_4b_pilot_report.md](qwen3_4b_pilot_report.md) — روش‌شناسی و نتایج پایلوت
- [kaggle_gpu_setup_and_troubleshooting.md](kaggle_gpu_setup_and_troubleshooting.md) — مستندات راه‌اندازی و عیب‌یابی Kaggle GPU

---

## 4. Historical Track A Course Write-ups (Preserved)

پیش‌نویس‌ها و گزارش‌های مرحله اول پروژه (طبقه‌بندی منبع دیتاست روی `notebooks/01–05`) بدون تغییر نگهداری شده‌اند:
- `Detecting_Silent_Failures_Final_Updated.docx`
- `Detecting_Silent_Failures_SVM_Compact_Final.docx` / `Detecting_Silent_Failures_SVM_Compact_Final.pdf`
- `Detecting_Silent_FailuresPearson_BBN_NBC_Performance_Evaluation.pdf`
