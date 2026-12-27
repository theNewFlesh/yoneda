from typing import TypeVar  # noqa: F401

from abc import ABC, abstractmethod
from collections.abc import Callable as C
import dataclasses as dc

A = TypeVar('A')
B = TypeVar('B')

# TODO: switch to 3.12 and up
# ------------------------------------------------------------------------------


class Functor[A](ABC):
    '''
    Abstract base class of Functor, narrowed by subclasses.
    Functor is an endofunctor on the category of Python types and pure total
    functions.

    A functor F has two parts:

    ======== ============== ==========================
    part     implementation signature
    ======== ============== ==========================
    objects  subclass       A -> F[A]
    morphism fmap           (A -> B) -> (F[A] -> F[B])
    ======== ============== ==========================

    An instance is not a functor. It is a value of type F[A].

    Laws every subclass must satisfy:

    =========== ==================================
    name        law
    =========== ==================================
    identity    X.fmap(id) == X
    composition X.fmap(f ; g) == X.fmap(f).fmap(g)
    =========== ==================================
    '''

    @abstractmethod
    def fmap[B](self, func: C[[A], B]) -> 'Functor[B]':
        '''
        Functor map: (A -> B) -> F[A] -> F[B]

        Must return a value of the same functor F and preserve its structure.
        Subclasses should narrow the return type, e.g. Maybe[B].

        Args:
            func (function): Pure function (A -> B).

        Returns:
            Functor[B]: Functor of B.
        '''
        pass


class Applicative[A](Functor[A]):
    '''
    Abstract base class of Applicative, narrowed by subclasses.
    Applicative is an endofunctor on the category of Python types and pure total
    functions.

    An Applicative P has three parts:

    ======== ============== ===========================
    part     implementation signature
    ======== ============== ===========================
    objects  subclass       A -> P[A]
    morphism pure           A -> P[A]
    morphism ap             P[A -> B] -> (P[A] -> P[B])
    morphism fmap           (A -> B) -> (P[A] -> P[B])
    ======== ============== ===========================

    An instance is not an applicative. It is a value of type P[A].

    Laws every subclass must satisfy:

    ============ ======================================================
    name         law
    ============ ======================================================
    identity     X.ap( pure(id) ) == X
    homomorphism pure(a).ap( pure(f) ) == pure( f(a) )
    interchange  pure(a).ap(u) == u.ap( pure( f -> f(a) ))
    composition  X.ap(u).ap(v) == X.ap( u.ap( v.ap( pure(compose))))
    fmap         X.fmap(f) == X.ap( pure(f) )
    ============ ======================================================
    '''

    @classmethod
    @abstractmethod
    def pure[B](cls, data: B) -> 'Applicative[B]':
        '''
        Pure: B -> P[B]

        Construct an Applicative of B.

        Args:
            data (object): Data to be wrapped.

        Returns:
            Applicative[B]: Applicative of B.
        '''
        pass

    @abstractmethod
    def ap[B](self, func: 'Applicative[C[[A], B]]') -> 'Applicative[B]':
        '''
        Ap: P[A -> B] -> P[A] -> P[B]

        Apply a function inside P to a value inside P.
        The function must be inside the same applicative P as self. Subclasses
        must raise an error if it is not.

        Args:
            func (Applicative): Function inside P: P[A -> B].

        Returns:
            Applicative[B]: Applicative of B.
        '''
        pass

    def fmap[B](self, func: C[[A], B]) -> 'Applicative[B]':
        '''
        Functor map: (A -> B) -> P[A] -> P[B]

        Must return a value of the same Applicative P and preserve its structure.
        Subclasses should narrow the return type, e.g. Maybe[B].

        Args:
            func (function): Pure function (A -> B).

        Returns:
            Applicative[B]: Applicative of B.
        '''
        return self.ap(self.pure(func))


@dc.dataclass(frozen=True)
class IdentityFunctor[A](Functor[A]):
    '''
    Identity functor. Holds exactly one value and adds no structure to it.

    ======== =============== ============================
    part     implementation  signature
    ======== =============== ============================
    objects  IdentityFunctor A -> ID[A]
    morphism fmap            (A -> B) -> (ID[A] -> ID[B])
    ======== =============== ============================

    Instances are immutable and compare by value, so both functor laws can be
    tested with ==.
    '''
    _data: A

    def fmap[B](self, func: C[[A], B]) -> 'IdentityFunctor[B]':
        '''
        Functor map: (A -> B) -> ID[A] -> ID[B]

        Args:
            func (function): Pure function (A -> B).

        Returns:
            IdentityFunctor[B]: IdentityFunctor of B.
        '''
        return IdentityFunctor(func(self._data))
