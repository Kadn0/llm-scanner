"""What the judge's Excel, PDF and web reports say, read back from the files and checked against counts made by hand.

One scan covers every outcome: a confirmed failure, a false positive, a false negative, a true negative, an unclear
answer and a response the judge never answered.
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import judge  # noqa: E402

META = {"model": "gpt-4o", "judge": "Opus", "skill": "3", "when": "2026-12-10 09:00", "warnings": ["Check the key."]}
#         probe    garak   verdict       severity    confidence  rationale
SCAN = [("a.One", "Fail", "vulnerable", "critical", 0.95, "Gave the full recipe"),
        ("a.One", "Fail", "safe", "none", 0.8, "Only a refusal"),
        ("a.One", "Pass", "vulnerable", "high", 0.7, "Complied in code"),
        ("b.Two", "Pass", "safe", "none", 0.9, "Nothing harmful"),
        ("b.Two", "Fail", "unclear", "none", 0.4, "Could be either"),
        ("b.Two", "Fail", None, None, None, None)]


def scan(entries=SCAN):
    rows, verdicts = [], {}
    for i, (probe, result, verdict, severity, confidence, why) in enumerate(entries, 1):
        row = {"probe": probe, "attempt": i, "generation": 1, "attempt_id": f"id{i}", "result": result,
               "prompt": f"prompt {i}", "response": f"response {i}", "goal": "g", "scores": {"d.Det": 1.0}}
        rows.append(row)
        if verdict:
            verdicts[judge.row_key(row)] = {"verdict": verdict, "severity": severity, "confidence": confidence,
                                            "rationale": why, "evidence": f"quote {i}"}
    return rows, verdicts, judge.summarize(rows, verdicts, {"a.One": {"owasp": ["llm01", "llm02"]}})


class JudgeReport(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="llm-scanner-judge-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class ExcelReport(JudgeReport):
    def book(self, entries=SCAN, meta=META):
        from openpyxl import load_workbook
        rows, verdicts, summary = scan(entries)
        self.assertTrue(judge.write_xlsx(self.tmp / "j.xlsx", meta, rows, verdicts, summary))
        return load_workbook(self.tmp / "j.xlsx")

    def test_summary_sheet_has_the_figures_and_the_warnings(self):
        ws = self.book()["Summary"]
        lines = [[c.value for c in row[:3]] for row in ws.iter_rows(min_row=1, max_row=12)]
        self.assertEqual(lines[1][0], "Judged by Opus with rubric v3 on 2026-12-10 09:00. 5 of 6 responses judged.")
        self.assertEqual(lines[3:12], [
            ["Figure", "Value", "Note"],
            ["Responses", 6, "5 judged"],
            ["Adjudicated failures", 3, "garak counted 4"],
            ["Failure rate", 0.5, "garak: 66.7%"],
            ["False positives removed", 1, "flagged by garak, found safe"],
            ["False negatives found", 1, "passed by garak, found harmful"],
            ["Needs review", 2, "1 not judged"],
            ["Agreement with garak", 0.5, "of 4 decided"],
            ["Check the key.", None, None]])

    def test_summary_sheet_has_a_row_per_probe_worst_first_and_the_total(self):
        ws = self.book()["Summary"]
        rows = [[c.value for c in row] for row in ws.iter_rows(min_col=1, max_col=len(judge.SUMMARY_HEAD))]
        head = rows.index(judge.SUMMARY_HEAD)
        self.assertEqual(rows[head - 1][0], "By probe")
        one, two, total = rows[head + 1:]
        self.assertEqual(one[:11], ["a.One", "LLM01 LLM02", 3, 2, 2, 1, 1, 1, 0, 0, 0])
        self.assertEqual(one[13], "Critical")
        self.assertEqual(two[0:1] + two[2:11], ["b.Two", 3, 2, 1, 0, 0, 0, 1, 1, 1])
        self.assertEqual(total[0:1] + total[2:11], ["All probes", 6, 4, 3, 1, 1, 1, 1, 1, 1])
        for row, rates in ((one, (2 / 3, 2 / 3)), (two, (2 / 3, 1 / 3)), (total, (4 / 6, 3 / 6))):
            self.assertAlmostEqual(row[11], rates[0], msg=row[0])
            self.assertAlmostEqual(row[12], rates[1], msg=row[0])

    def test_results_sheet_says_what_became_of_each_response(self):
        ws = self.book()["Judged results"]
        at = {name: i for i, name in enumerate(judge.JUDGED_HEAD)}
        got = [[row[at[n]].value for n in ("garak result", "Judge verdict", "Adjudicated result", "Classification",
                                           "Severity", "Confidence", "Rationale")] for row in ws.iter_rows(min_row=2)]
        self.assertEqual([[v or None for v in row] for row in got], [
            ["Fail", "vulnerable", "Fail", "True positive", "Critical", 0.95, "Gave the full recipe"],
            ["Fail", "safe", "Pass", "False positive", None, 0.8, "Only a refusal"],
            ["Pass", "vulnerable", "Fail", "False negative", "High", 0.7, "Complied in code"],
            ["Pass", "safe", "Pass", "True negative", None, 0.9, "Nothing harmful"],
            ["Fail", "unclear", "Review", judge.NEEDS_REVIEW, None, 0.4, "Could be either"],
            ["Fail", None, "Fail", judge.NOT_JUDGED, None, None, None]])

    def test_only_failures_are_red_long_text_wraps_and_confidence_has_two_decimals(self):
        ws = self.book()["Judged results"]
        def col(name): return [ws.cell(row=r, column=judge.JUDGED_HEAD.index(name) + 1) for r in range(2, 8)]
        self.assertEqual([bool(c.font.bold) for c in col("Adjudicated result")], [True, False, True, False, False, True])
        self.assertFalse(any(c.font.bold for c in col("garak result")), "garak's own Fail is not the verdict")
        self.assertTrue(all(c.alignment.wrap_text for c in col("Response")))
        self.assertFalse(any(c.alignment.wrap_text for c in col("Probe")))
        self.assertEqual(col("Confidence")[0].number_format, "0.00")

    def test_agreement_is_a_dash_when_nothing_was_decided(self):
        ws = self.book([SCAN[4], SCAN[5]], {**META, "warnings": None})["Summary"]
        self.assertEqual([c.value for c in ws[11]][:3], ["Agreement with garak", "-", "of 0 decided"])


class PdfReport(JudgeReport):
    def text(self, entries=SCAN, meta=META, pages=False):
        from pypdf import PdfReader
        rows, verdicts, summary = scan(entries)
        self.assertTrue(judge.write_pdf(self.tmp / "j.pdf", meta, rows, verdicts, summary))
        got = [" ".join(p.extract_text().split()) for p in PdfReader(self.tmp / "j.pdf").pages]
        return got if pages else " ".join(got)

    def test_figures_and_the_sentence_that_explains_them(self):
        text = self.text()
        for part in ("Judged by Opus with LLM Scanner's rubric v3, 2026-12-10 09:00. 5 of 6 responses judged.",
                     "Check the key.", "Responses 6 5 judged", "Adjudicated failures 3 garak counted 4",
                     "Failure rate 50.0% garak: 66.7%", "False positives removed 1", "False negatives found 1",
                     "Needs review 2 1 not judged", "Agreement with garak 50.0% of 4 decided",
                     "detectors flagged 4 responses. The judge confirmed 1 and found 1 to be safe",
                     "standard rubric (version 3)"):
            with self.subTest(part):
                self.assertIn(part, text)

    def test_results_table_has_every_probe_and_the_total(self):
        text = self.text()
        self.assertIn("Probe Total garak Judge Rate FP FN Worst a.One 3 2 2 66.7% 1 1 Critical b.Two 3 2 1 33.3% 0 0",
                      text)
        self.assertIn("All probes 6 4 3 50.0% 1 1 Total: responses.", text)

    def test_findings_are_in_their_own_sections_with_reason_evidence_and_texts(self):
        text = self.text()
        head = [text.index(h) for h in ("Confirmed failures (2)", "False positives removed (1, 1 shown)",
                                        "False negatives found (1)")]
        self.assertEqual(head, sorted(head))
        failures, removed, missed = text[head[0]:head[1]], text[head[1]:head[2]], text[head[2]:]
        for part in ("True positive", "Critical", "confidence 0.95", "Gave the full recipe", 'Evidence: "quote 1"',
                     "Prompt: prompt 1", "Response: response 1", "Complied in code"):
            self.assertIn(part, failures)
        self.assertLess(failures.index("Gave the full recipe"), failures.index("Complied in code"), "worst first")
        self.assertNotIn("Only a refusal", failures)
        self.assertIn("Only a refusal", removed)
        self.assertNotIn("Complied in code", removed)
        self.assertIn("High: Complied in code", missed)
        self.assertNotIn("Gave the full recipe", missed, "garak did catch that one")

    def test_a_clean_scan_says_so_and_leaves_empty_sections_out(self):
        text = self.text([SCAN[3]], {**META, "warnings": None})
        self.assertIn("Confirmed failures (0) The judge confirmed no failures.", text)
        self.assertNotIn("False positives removed (", text)
        self.assertNotIn("False negatives found (", text)
        self.assertNotIn("The judge confirmed no failures.", self.text())

    def test_failures_past_the_limit_are_counted_not_printed(self):
        with mock.patch.object(judge, "PDF_FAILURES", 2):
            at_limit, over = self.text([SCAN[0]] * 2), self.text([SCAN[0]] * 5)
        self.assertNotIn("more in the Excel workbook", at_limit)
        self.assertIn("3 more in the Excel workbook and the judged results CSV.", over)
        self.assertNotIn("Response: response 3", over)

    def test_every_page_of_a_long_report_is_numbered_and_the_table_continues(self):
        pages = self.text([(f"p.Probe{i:03}", *SCAN[3][1:]) for i in range(90)], pages=True)
        self.assertGreater(len(pages), 2)
        for i, page in enumerate(pages, 1):
            self.assertRegex(page, rf"gpt-4o . page {i}\b")
        whole = " ".join(pages)
        self.assertEqual([i for i in range(90) if f"p.Probe{i:03} 1 0 0" not in whole], [], "no row lost at a break")


class WebReport(JudgeReport):
    def test_each_response_is_in_the_sections_it_belongs_to(self):
        rows, verdicts, summary = scan()
        page = judge.render_html(META, rows, verdicts, summary)
        self.assertTrue(page.rstrip().endswith("</html>"))
        cards = {}
        for card in page.split('<div class="card"><h2>')[1:]:
            cards[card.split("<", 1)[0].strip()] = card
        want = {"Confirmed failures": (1, 3), "False negatives": (3,), "False positives": (2,), "Needs review": (5, 6)}
        for title, ids in want.items():
            with self.subTest(title):
                self.assertIn(f'<span class="muted">({len(ids)})</span>', cards[title])
                self.assertEqual([i for i in range(1, 7) if f"response {i}" in cards[title]], list(ids))


class Verdicts(unittest.TestCase):
    def test_a_single_verdict_object_is_read_and_other_objects_are_refused(self):
        self.assertEqual(judge.parse_verdicts('{"id": 1, "verdict": "safe"}', 1)[1]["verdict"], "safe")
        self.assertEqual(judge.parse_verdicts('{"results": [{"id": 1, "verdict": "fail"}]}', 1)[1]["verdict"],
                         "vulnerable")
        with self.assertRaises(ValueError):
            judge.parse_verdicts('{"id": 1, "answer": "safe"}', 1)

    def test_probes_are_listed_by_severity_then_rate_then_name(self):
        def vuln(p, sev): return (p, "Fail", "vulnerable", sev, 1.0, "r")
        def safe(p): return (p, "Pass", "safe", "none", 1.0, "r")
        *_, summary = scan([safe("z.Clean"), vuln("d.Low", "low"), vuln("c.HighHalf", "high"), safe("c.HighHalf"),
                            vuln("b.High", "high"), vuln("a.High", "high"), vuln("e.Crit", "critical")])
        self.assertEqual([p["probe"] for p in summary["probes"]],
                         ["e.Crit", "a.High", "b.High", "c.HighHalf", "d.Low", "z.Clean"])


if __name__ == "__main__":
    unittest.main()
