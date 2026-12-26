from typing import TypeVar  # noqa: F401

from abc import ABC, abstractmethod
from collections.abc import Callable as C

A = TypeVar('A')
B = TypeVar('B')
# ------------------------------------------------------------------------------


class Functor[A](ABC):
    '''
    Abstract base class of Functor, narrowed by subclasses.
    Functor is an endofunctor on the category of Python types and pure total
    functions.

    A functor F has two parts:

    ========= ============== ==========================
    part      implementation signature
    ========= ============== ==========================
    objects   subclass       A -> F[A]
    morphisms fmap           (A -> B) -> (F[A] -> F[B])
    ========= ============== ==========================

    An instance is not a functor. It is a value of type F[A].

    Laws every subclass must satisfy:

    =========== ==============================================
    name        law
    =========== ==============================================
    identity    x.fmap(lambda a: a) == x
    composition x.fmap(lambda a: g(f(a))) == x.fmap(f).fmap(g)
    =========== ==============================================
    '''

    @abstractmethod
    def fmap[B](self, func: C[[A], B]) -> 'Functor[B]':
        '''
        Functor map: (A -> B) -> FA -> FB

        Must return a value of the same functor F and preserve its structure.
        Subclasses should narrow the return type, e.g. Maybe[B].

        Args:
            func (function): Pure function (A -> B).

        Returns:
            Functor[B]: Functor of B.
        '''
        pass
