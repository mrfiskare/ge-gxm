import unittest

from framedumps import fault_command


class FaultCommandTests(unittest.TestCase):
    def test_names_a_primitive_fault_word(self):
        self.assertEqual(fault_command(0x040302A0), {
            'word': '0x040302A0', 'opcode': '0x04', 'name': 'PRIM'})

    def test_names_a_palette_load_fault_word(self):
        self.assertEqual(fault_command(0xC400151E), {
            'word': '0xC400151E', 'opcode': '0xC4', 'name': 'CLUTLOAD'})


if __name__ == '__main__':
    unittest.main()
