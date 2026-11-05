import unittest

from observatory.allocation import gpu_cotenants

SQUEUE = """5812|apmc5|obs-2ca3158c|gres/shard:user:12|23:53
5821|cseo|g2-group1-30|gres/shard:user:2|0:11
5759|yliu|jhub-yliu|N/A|2:34:40
5830|apmc5|obs-other|gres/gpu:admin:1|0:05
garbage line
"""


class CotenantProbeTests(unittest.TestCase):
    def test_probe_lists_the_other_holders_of_our_card_and_skips_the_own_job_other_cards_and_cpu_jobs(self):
        rows = gpu_cotenants(own_job_id="5812", user="apmc5", squeue=SQUEUE)
        # the own job holds user shards, so the admin card's job is not a co-tenant and the CPU job never is
        self.assertEqual([row["job_id"] for row in rows], ["5821"])
        self.assertEqual(
            rows[0], {"job_id": "5821", "user": "cseo", "name": "g2-group1-30", "tres": "gres/shard:user:2", "elapsed": "0:11", "same_account": False}
        )
        # from the admin card's job, the user card's jobs are not co-tenants
        self.assertEqual(gpu_cotenants(own_job_id="5830", user="apmc5", squeue=SQUEUE), [])
        # without an own job every GPU holder on the node is listed
        self.assertEqual([row["job_id"] for row in gpu_cotenants(None, user="apmc5", squeue=SQUEUE)], ["5812", "5821", "5830"])
        self.assertEqual(gpu_cotenants(own_job_id="5812", user="apmc5", squeue=""), [])
