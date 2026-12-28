from typing import Any  # noqa: F401
from typing import Callable as C  # noqa: F401

from dataclasses import dataclass

from yoneda.base import Bimonad, Monad
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Identity[A](Bimonad[A]):
    _data: A

    @classmethod
    def pure[B](cls, data: B) -> 'Identity[B]':
        return Identity(data)

    def bind[B](self, func: 'C[[A], Monad[B]]') -> 'Identity[B]':
        result = func(self._data)
        if not isinstance(result, Identity):
            raise TypeError(f'{result} is not an Identity.')
        return result

    def extend[B](self, func: 'C[[Identity[A]], B]') -> 'Identity[B]':
        return self.pure(func(self))

    def extract(self) -> A:
        return self._data


@dataclass(frozen=True)
class Maybe[A](Monad[A]):
    _constructor: str
    _data: Any = None

    @classmethod
    def just[B](cls, data: B) -> 'Maybe[B]':
        '''
        Construct a Maybe of a value.

        Args:
            data (object): Value.

        Returns:
            Maybe: Just value.
        '''
        return Maybe('just', data)

    @classmethod
    def nothing(cls) -> 'Maybe[Any]':
        '''
        Construct an empty Maybe.

        Returns:
            Maybe: Nothing.
        '''
        return Maybe('nothing')

    def bind[B](self, func: 'C[[A], Monad[B]]') -> 'Maybe[B]':
        '''
        Bind: (A -> M[B]) -> M[A] -> M[B]

        Must return a value of the same Maybe M and preserve its structure.

        Args:
            func (function): Pure function (A -> M[B]).

        Raises:
            TypeError: If func does not return a Maybe.

        Returns:
            Maybe[B]: Maybe of B.
        '''
        if self._constructor == 'nothing':
            return Maybe.nothing()

        result = func(self._data)
        if not isinstance(result, Maybe):
            raise TypeError(f'{result} is not a Maybe.')
        return result

    @classmethod
    def pure[B](cls, data: B) -> 'Maybe[B]':
        '''
        Pure: B -> M[B]

        Construct a Maybe of B.

        Args:
            data (object): Data to be wrapped.

        Returns:
            Maybe[B]: Maybe of B.
        '''
        return Maybe.just(data)

    def __repr__(self) -> str:
        '''
        str: Just(value) or Nothing
        '''
        if self._constructor == 'nothing':
            return 'Nothing'
        return f'Just({self._data!r})'


# class Try(ym.Monad, Generic[A]):
#     @classmethod
#     def success(cls, value):
#         # type: (A) -> Try[A]
#         '''
#         Success constructor for Try class.

#         Args:
#             value (object): Non-error value.

#         Returns:
#             Maybe: Try monad of value.
#         '''
#         return ym.succeed(cls, value)

#     @classmethod
#     def failure(cls, error):
#         # type: (Exception) -> Try[Exception]
#         '''
#         Success constructor for Try class.

#         Args:
#             error (Exception): Error.

#         Returns:
#             Maybe: Try monad of error.
#         '''
#         return ym.fail(cls, error)

#     def __repr__(self):
#         # type: () -> str
#         '''String representation of monad.'''
#         return f'{self.state.capitalize()}({self._data})'

#     @property
#     def state(self):
#         # type: () -> str
#         '''State of monad. Either success or failure.'''
#         if isinstance(self._data, Exception):
#             return 'failure'
#         return 'success'

#     def fmap(self, func):
#         # type: (C[[A], B]) -> Try[B | Exception]
#         '''
#         Functor map: (A -> B) -> MB

#         Given a function A to B, return a Monad of B (MB).
#         Example: m.fmap(lambda x: x + 2)

#         Args:
#             func (function): Function (A -> B).

#         Returns:
#             Try[B]: Try Monad of B.
#         '''
#         try:
#             return super().fmap(func)  # type: ignore
#         except Exception as error:
#             return self.fail(error)

#     def bind(self, func):
#         # type: (C[[A], Monad[B]]) -> Try[B | Exception]
#         '''
#         Bind: (A -> MB) -> MB

#         Given a function A to MB, return a Monad of B (MB).

#         Args:
#             func (function): Function (A -> MB).

#         Returns:
#             Try[B]: Try Monad of B.
#         '''
#         try:
#             return super().bind(func)  # type: ignore
#         except Exception as error:
#             return self.fail(error)

#     def app(self, monad_func):
#         # type: (Monad[C[[A], B]]) -> Try[B | Exception]
#         '''
#         Applicative: M(A -> B) -> MB

#         Given a Monad of a function A to B, return a Monad of B (MB).

#         Args:
#             monad_func (Monad): Monad of function (A -> B).

#         Returns:
#             Try[B]: Try Monad of B.
#         '''
#         try:
#             return super().app(monad_func)  # type: ignore
#         except Exception as error:
#             return self.fail(error)
