from typing import Any  # noqa: F401
from typing import Callable as C  # noqa: F401

from dataclasses import dataclass
from functools import partial

from lunchbox.infix import BitwiseInfix

from yoneda.base import Bimonad, Monad
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Morphism(BitwiseInfix):
    '''
    Morphism wraps a function, so that it can be composed and curried with infix
    operators. It can be used as a decorator.

    Infix operators have equal precedence, so chains run left to right:

    ====== ======= =================================
    infix  name    signature
    ====== ======= =================================
    f >> g compose (A -> B) -> (B -> C) -> (A -> C)
    f << a curry   ((A, B) -> C) -> A -> (B -> C)
    ====== ======= =================================

    Only one side of >> needs to be a Morphism.

    Laws:

    ============== ================================
    name           law
    ============== ================================
    left identity  id >> f == f
    right identity f >> id == f
    associativity  (f >> g) >> h == f >> (g >> h)
    ============== ================================

    Args:
        _func (function): Function to be wrapped.
    '''
    _func: C[..., Any]
    _infix_lookup = {'>>': '_compose', 'r>>': '_rcompose', '<<': '_curry'}

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        '''
        Call wrapped function.

        Args:
            *args (optional): Positional arguments.
            **kwargs (optional): Keyword arguments.

        Returns:
            object: Result of function.
        '''
        return self._func(*args, **kwargs)

    def _compose(self, func: C[..., Any]) -> 'Morphism':
        '''
        Compose: (A -> B) -> (B -> C) -> (A -> C)

        Example: (f >> g)(a) == g(f(a))

        Args:
            func (function): Function to be called second.

        Returns:
            Morphism: Self, then func.
        '''
        if not callable(func):
            return NotImplemented
        return Morphism(lambda *args, **kwargs: func(self.__call__(*args, **kwargs)))

    def _rcompose(self, func: C[..., Any]) -> 'Morphism':
        '''
        Compose, where the left function is not a Morphism.

        Example: (func >> self)(a) == self(func(a))

        Args:
            func (function): Function to be called first.

        Returns:
            Morphism: Func, then self.
        '''
        if not callable(func):
            return NotImplemented
        return Morphism(func)._compose(self)

    def _curry(self, data: Any) -> 'Morphism':
        '''
        Curry: ((A, B) -> C) -> A -> (B -> C)

        Fills in the first argument of self.
        Example: (f << a)(b) == f(a, b)

        Args:
            data (object): First argument.

        Returns:
            Morphism: Function of the remaining arguments.
        '''
        return Morphism(partial(self._func, data))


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

    @property
    def data(self) -> A | None:
        '''
        Any: The monad data.
        '''
        return self._data

    @property
    def constructor(self) -> str:
        '''
        str: The monad constructor.
        '''
        return self._constructor


@dataclass(frozen=True)
class Try[A](Monad[A]):
    _constructor: str
    _data: Any = None

    @classmethod
    def success[B](cls, data: B) -> 'Try[B]':
        '''
        Construct a Try of a value.

        Args:
            data (object): Value.

        Returns:
            Try: Success of value.
        '''
        return Try('success', data)

    @classmethod
    def fail(cls, error: Exception) -> 'Try[Any]':
        '''
        Construct a Try of an error.

        Args:
            error (Exception): Error.

        Returns:
            Try: Fail of error.
        '''
        return Try('fail', error)

    def bind[B](self, func: 'C[[A], Monad[B]]') -> 'Try[B]':
        '''
        Bind: (A -> M[B]) -> M[A] -> M[B]

        Must return a value of the same Try M and preserve its structure.
        If self is a failure, it is returned and func is not called.
        Any Exception raised by func is caught and returned as a failure. Left
        identity therefore only holds for functions that do not raise.

        Args:
            func (function): Pure function (A -> M[B]).

        Raises:
            TypeError: If func does not return a Try.

        Returns:
            Try[B]: Try of B.
        '''
        if self._constructor == 'fail':
            return Try.fail(self._data)

        try:
            result = func(self._data)
        except Exception as error:
            return Try.fail(error)

        if not isinstance(result, Try):
            raise TypeError(f'{result} is not a Try.')
        return result

    @classmethod
    def pure[B](cls, data: B) -> 'Try[B]':
        '''
        Pure: B -> M[B]

        Construct a Try of B.

        Args:
            data (object): Data to be wrapped.

        Returns:
            Try[B]: Try of B.
        '''
        return Try.success(data)

    def __repr__(self) -> str:
        '''
        str: Success(value) or Fail(error)
        '''
        if self._constructor == 'fail':
            return f'Fail({self._data!r})'
        return f'Success({self._data!r})'

    @property
    def data(self) -> A | Exception:
        '''
        Any: The monad data.
        '''
        return self._data

    @property
    def constructor(self) -> str:
        '''
        str: The monad constructor.
        '''
        return self._constructor
