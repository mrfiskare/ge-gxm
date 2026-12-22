import unittest

from ppplay import ALIGN, SHORT, SLAB, Builder, texture_tail


class TextureTailTests(unittest.TestCase):
    def test_a_short_block_is_followed_by_the_recordings_next_bytes(self):
        buf = memoryview(bytes(range(256))*64)
        self.assertEqual(texture_tail(ALIGN, 64, buf), bytes(buf[ALIGN+64:ALIGN+64+SHORT]))

    def test_nothing_follows_past_the_slab(self):
        buf = memoryview(bytes(2*SLAB))
        self.assertEqual(len(texture_tail(SLAB-96, 64, buf)), 32)
        self.assertEqual(texture_tail(SLAB-32, 64, buf), b'')

    def test_a_block_mapped_alone_or_long_has_no_tail(self):
        buf = memoryview(bytes(SLAB))
        self.assertEqual(texture_tail(ALIGN+1, 64, buf), b'')
        self.assertEqual(texture_tail(0, SHORT+1, buf), b'')

    def test_blocks_that_differ_only_in_their_tail_have_places_of_their_own(self):
        builder = Builder([], 6)
        first, second = builder.place(b'same', b'one'), builder.place(b'same', b'two')
        self.assertNotEqual(first, second)
        self.assertEqual(bytes(builder.window[second:second+7]), b'sametwo')
        self.assertEqual(builder.place(b'same', b'one'), first)


if __name__ == '__main__':
    unittest.main()
