import unittest
from normalise import normalise, words

class T(unittest.TestCase):
    def test_matras_kept(self):
        s = 'मराठी भाषा आहे.'
        self.assertEqual(normalise(s), 'मराठी भाषा आहे')
    def test_nukta_kept(self):
        self.assertIn('\u093c', normalise('क़लम'))  # nukta preserved
    def test_digits(self):
        self.assertEqual(normalise('२०२६ मध्ये'), '2026 मध्ये')
    def test_danda_and_comma(self):
        self.assertEqual(words('होय। नाही, ठीक'), ['होय', 'नाही', 'ठीक'])
    def test_zwj_removed(self):
        self.assertEqual(normalise('क्\u200dष'), 'क्ष'.replace('\u200d', ''))
    def test_latin_lower(self):
        self.assertEqual(normalise('GST Return'), 'gst return')
    def test_empty(self):
        self.assertEqual(normalise(None), '')

if __name__ == '__main__':
    unittest.main()
