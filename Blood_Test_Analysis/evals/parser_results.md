# Parser evaluation

`python evals/parser_eval.py`, run on 16 December 2026. Every row in `labels.json` was
written by hand from the PDF (the two synthetic reports' rows come from the script that
draws them), not from the parser's output.

| Report | Pages | Labelled rows | Rows found | Extra rows | Status right | Agrees with lab's H/L flag | Old parser rows found | Critical values |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lalpath_dummy_cbc.pdf | 1 | 20 | 20/20 | 0 | 20/20 | 0/0 | 20/20 | - |
| drlogy_sample_cbc.pdf | 1 | 14 | 14/14 | 0 | 14/14 | 2/2 | 14/14 | - |
| bharat_labs_dummy_6pages.pdf | 6 | 29 | 29/29 | 0 | 29/29 | 0/0 | 2/29 | - |
| synthetic_lipid_lft_kft.pdf | 2 | 17 | 17/17 | 0 | 17/17 | 4/4 | 9/17 | - |
| synthetic_critical_cbc.pdf | 1 | 8 | 8/8 | 0 | 8/8 | 3/3 | 5/8 | 4/4 found, 0 false |
| **All** | | **88** | **88/88 (100%)** | 0 | **88/88** | 9/9 | 50/88 (57%) | |

False critical alerts on the non-critical reports: 0.

**How to read this.** The parser was rewritten while looking at these reports, so 88/88 is
a regression check (these layouts keep working), not an estimate of accuracy on labs it has
never seen. The useful comparison is the old parser on the same reports: 50/88 rows (57%). It
missed almost all of the 6-page Bharat Labs report (range before the unit, a method column
after it) and every `> 40`, `up to`, `1,50,000` and trailing `H`/`L` row.

What the reports cover: range before or after the unit, a method column, `<`, `<=`, `>`,
`>=`, `up to`, `to` and en-dash ranges, Indian and Western thousands separators, lab flags
written as words or single letters (before or after the range), values exactly on a limit,
repeated rows with the same name (Basophils % and absolute), and multi-page reports with
the header repeated on every page.

Known gaps (these rows are skipped, so they are never flagged wrongly, but they are not analysed):

- results without a numeric value or range ("NOT DETECTED", "NON REACTIVE", blood group);
- results given as a range, such as "Pus cells 2-4 /HPF";
- trend tables with several dates in one row (one hospital layout prints five visits side by side);
- scanned PDFs with no text layer. If no row at all is found, the API stops and sends nothing to the LLM.

`lalpath_dummy_cbc.pdf` and `drlogy_sample_cbc.pdf` are the repo's `data/blood_test_report_1.pdf` and `data/report2.pdf`.
The Bharat Labs report is a public dummy report from the lab's website. It is not committed
(the lab does not allow reproduction); to include it, save it as
`evals/samples/bharat_labs_dummy_6pages.pdf`.
