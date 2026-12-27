from collections.abc import Callable as C

from dataclasses import dataclass

from yoneda.base import Functor
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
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
