import struct
import unittest

import ppplay
from framecut import cuts


class CutTests(unittest.TestCase):
    def test_cut_keeps_relocated_resource_and_only_earlier_writes(self):
        commands = [0x01000020, 0x04030003, 0x04030003, 0x0f000000, 0x0c000000]
        memory = struct.pack('<5I',*commands).ljust(32,b'\0') + b'resource'
        writes = [ppplay.WRITE.pack(at,0,4,0,1,0) for at in (4,8,12)]
        job = (ppplay.HEADER.pack(ppplay.MAGIC,len(memory),272,5,3,4,0x04000000,512) +
               memory + b''.join(writes) + b'data')
        (_, result), = cuts(job,[1])
        self.assertEqual(ppplay.HEADER.unpack_from(result)[3:6], (4,1,4))
        self.assertEqual(struct.unpack_from('<4I',result,32), (*commands[:2],*commands[-2:]))
        self.assertEqual(result[64:72], b'resource')
        self.assertEqual(result[72:], writes[0] + b'data')
