import unittest

from baseline.process_scene_shortlist import build_jobs


class ProcessSceneShortlistTests(unittest.TestCase):
    def test_jobs_keep_training_names_and_use_heavy_strength(self):
        rows = [
            {"name": "0001.png", "group": "agricultural", "rank": "1"},
            {"name": "0002.png", "group": "agricultural", "rank": "2"},
            {"name": "0003.png", "group": "barren", "rank": "1"},
            {"name": "0004.png", "group": "barren", "rank": "2"},
        ]
        jobs = build_jobs(rows, {row["name"] for row in rows})
        self.assertEqual([job["severity"] for job in jobs], ["heavy"] * 4)
        self.assertEqual(len({job["output_name"] for job in jobs}), 4)

    def test_job_builder_rejects_nontraining_image(self):
        with self.assertRaisesRegex(ValueError, "outside training fold"):
            build_jobs([{"name": "val.png", "group": "barren", "rank": "1"}], set())

    def test_full_candidate_list_without_rank_gets_group_ranks(self):
        rows = [
            {"name": "0001.png", "group": "agricultural"},
            {"name": "0002.png", "group": "barren"},
            {"name": "0003.png", "group": "agricultural"},
        ]
        jobs = build_jobs(rows, {row["name"] for row in rows})
        self.assertEqual([(job["group"], job["rank"], job["severity"]) for job in jobs],
                         [("agricultural", 1, "heavy"),
                          ("barren", 1, "heavy"),
                          ("agricultural", 2, "heavy")])


if __name__ == "__main__":
    unittest.main()
