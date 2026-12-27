import math
import unittest

from lunchbox.enforce import EnforceError

import yoneda.classes as yc
import yoneda.monad as ym
# ------------------------------------------------------------------------------


class MaybeTests(unittest.TestCase):
    def test_just(self):
        result = yc.Maybe.just(5)
        self.assertIsInstance(result, yc.Maybe)
        self.assertEqual(result.unwrap(), 5)

    def test_nothing(self):
        result = yc.Maybe.nothing()
        self.assertIsInstance(result, yc.Maybe)

    def test_repr(self):
        result = str(yc.Maybe.just(5))
        self.assertEqual(result, 'Just(5)')

        result = str(yc.Maybe.nothing())
        self.assertEqual(result, 'Nothing')

    def test_state(self):
        result = yc.Maybe.just(5).state
        self.assertEqual(result, 'just')

        result = yc.Maybe('nan').state
        self.assertEqual(result, 'just')

        result = yc.Maybe.nothing().state
        self.assertEqual(result, 'nothing')

        result = yc.Maybe(None).state
        self.assertEqual(result, 'nothing')

        result = yc.Maybe(math.nan).state
        self.assertEqual(result, 'nothing')


class TryTests(unittest.TestCase):
    def test_success(self):
        result = yc.Try.success(5)
        self.assertIsInstance(result, yc.Try)

        with self.assertRaises(EnforceError):
            yc.Try.success(ValueError('foo'))

    def test_failure(self):
        result = yc.Try.failure(ValueError('foo'))
        self.assertIsInstance(result, yc.Try)

        with self.assertRaises(EnforceError):
            yc.Try.failure(99)

    def test_repr(self):
        result = str(yc.Try.success(5))
        self.assertEqual(result, 'Success(5)')

        result = str(yc.Try.failure(ValueError('foo')))
        expected = 'Failure(' + str(ValueError('foo')) + ')'
        self.assertEqual(result, expected)

    def test_state(self):
        result = yc.Try(5).state
        self.assertEqual(result, 'success')

        result = yc.Try(ValueError('foo')).state
        self.assertEqual(result, 'failure')

    def test_fmap(self):
        result = yc.Try(2).fmap(lambda x: x + 1)
        self.assertEqual(result.unwrap(), 3)

        # error
        result = yc.Try(2).fmap(lambda x: x + 'foo')
        self.assertEqual(type(result.unwrap()), TypeError)

    def test_bind(self):
        result = yc.Try(2).bind(lambda x: ym.Monad(x + 1))
        self.assertEqual(result.unwrap(), 3)
        self.assertEqual(result.__class__.__name__, 'Monad')

        # error
        result = yc.Try(2).bind(lambda x: ym.Monad(x + 'foo'))
        self.assertEqual(type(result.unwrap()), TypeError)

    def test_app(self):
        result = yc.Try(2).app(ym.Monad(lambda x: x + 1))
        self.assertEqual(result.unwrap(), 3)

        # error
        result = yc.Try(2).app(ym.Monad(lambda x: x + 'foo'))
        self.assertEqual(type(result.unwrap()), TypeError)
