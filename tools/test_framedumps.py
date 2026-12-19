import unittest

from framedumps import colour_verdict, fault_command


class FaultCommandTests(unittest.TestCase):
    def test_names_a_primitive_fault_word(self):
        self.assertEqual(fault_command(0x040302A0), {
            'word': '0x040302A0', 'opcode': '0x04', 'name': 'PRIM'})

    def test_names_a_palette_load_fault_word(self):
        self.assertEqual(fault_command(0xC400151E), {
            'word': '0xC400151E', 'opcode': '0xC4', 'name': 'CLUTLOAD'})


class ColourEvidenceTests(unittest.TestCase):
    def test_return_without_picture_is_not_no_reference(self):
        self.assertEqual(colour_verdict({'rc': 0}, None, False, False)['outcome'], 'crashed')

    def test_failed_replay_is_not_no_reference(self):
        self.assertEqual(colour_verdict({'rc': -3}, None, False, False)['outcome'], 'refused')

    def test_only_completed_capture_can_lack_a_reference(self):
        self.assertEqual(colour_verdict({'rc': 0}, None, True, False)['outcome'], 'no reference')


if __name__ == '__main__':
    unittest.main()
