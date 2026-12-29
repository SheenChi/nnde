import unittest
from deploy.release import check_fresh


class Gate(unittest.TestCase):
    def test_rejects_incomplete_invalid_and_low_coverage(self):
        row = dict(
            complete=True,
            registered=9,
            prefix=7,
            siblings=10,
            matched=10,
            missed=[],
            unseen=0,
            indirect=0,
            unsupported=[],
        )
        check_fresh([row] * 3, 3)
        for diff in (
            dict(complete=False),
            dict(unsupported=[[2, 1]]),
            dict(matched=5, missed=[[1, 2]] * 5),
            dict(unseen=1),
            dict(indirect=1),
        ):
            with self.assertRaises(ValueError):
                check_fresh([row, row, dict(row, **diff)], 3)
        with self.assertRaises(ValueError):
            check_fresh([row, row], 3)
