'''
Base contains the abstract base classes: Functor, Applicative, Monad, Comonad
and Bimonad.

Haskell equivalence table:

    ======= ====== ======== ===== =========== ========================
    **Python**     **Haskell**
    -------------- ---------------------------------------------------
    method  infix  function infix class       signature
    ======= ====== ======== ===== =========== ========================
    fmap    X / f  fmap     <$>   Functor     (a -> b) -> f a -> f b
    pure           pure           Applicative a -> f a
    ap      X * u           <*>   Applicative f (a -> b) -> f a -> f b
    bind    X // f          >>=   Monad       m a -> (a -> m b) -> m b
    then    X % Y           >>    Monad       m a -> m b -> m b
    extract        extract        Comonad     w a -> a
    extend  X @ f  extend   <<=   Comonad     (w a -> b) -> w a -> w b
    ======= ====== ======== ===== =========== ========================

Python methods take the box first, as self. So X / f, X * u and X @ f have their
operands in the opposite order to the Haskell operators listed.
'''

from abc import ABC, abstractmethod
from collections.abc import Callable as C

from lunchbox.infix import ArithmeticInfix, MathInfix

# TODO: switch to 3.12 and up
# ------------------------------------------------------------------------------


class Functor[A](ArithmeticInfix, MathInfix, ABC):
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

    Infix operators all have equal precedence, so chains run left to right:

    ===== =========
    infix method
    ===== =========
    X / f X.fmap(f)
    ===== =========
    '''

    _infix_lookup = {'/': 'fmap'}

    def __init__(self) -> None:
        '''
        Construct Functor. Does not call super().__init__, because ArithmeticInfix
        and MathInfix would replace _infix_lookup with an empty table.
        '''
        pass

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

    An Applicative P has four parts:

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

    ============ ==========================================
    name         law
    ============ ==========================================
    composition  X.ap(u ; v) == X.ap(u).ap(v)
    fmap         X.fmap(f) == X.ap( pure(f) )
    homomorphism pure(a).ap( pure(f) ) == pure( f(a) )
    identity     X.ap( pure(id) ) == X
    interchange  pure(a).ap(u) == u.ap( pure( f -> f(a) ) )
    ============ ==========================================

    Infix operators all have equal precedence, so chains run left to right:

    ===== =========
    infix method
    ===== =========
    X / f X.fmap(f)
    X * u X.ap(u)
    ===== =========
    '''

    _infix_lookup = {'/': 'fmap', '*': 'ap'}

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


class Monad[A](Applicative[A]):
    '''
    Abstract base class of Monad, narrowed by subclasses.
    Monad is a monoid in the category of endofunctors, which are on the category
    of Python types and pure total functions.

    A Monad M has five parts:

    ======== ============== ===========================
    part     implementation signature
    ======== ============== ===========================
    objects  subclass       A -> M[A]
    morphism pure           A -> M[A]
    morphism ap             M[A -> B] -> (M[A] -> M[B])
    morphism fmap           (A -> B) -> (M[A] -> M[B])
    morphism bind           (A -> M[B]) -> (M[A] -> M[B])
    ======== ============== ===========================

    An instance is not a Monad. It is a value of type M[A].

    Laws every subclass must satisfy:

    ============== ==========================================
    name           law
    ============== ==========================================
    composition    X.ap(u ; v) == X.ap(u).ap(v)
    fmap           X.fmap(f) == X.ap( pure(f) )
    homomorphism   pure(a).ap( pure(f) ) == pure( f(a) )
    identity       X.ap( pure(id) ) == X
    interchange    pure(a).ap(u) == u.ap( pure( f -> f(a) ) )
    left identity  pure(a).bind(f) == f(a)
    right identity X.bind(pure) == X
    associativity  X.bind(f ; g) == X.bind(f).bind(g)
    ap             X.ap(u) == u.bind( f -> X.fmap(f) )
    ============== ==========================================

    Infix operators all have equal precedence, so chains run left to right:

    ====== =========
    infix  method
    ====== =========
    X / f  X.fmap(f)
    X * u  X.ap(u)
    X // f X.bind(f)
    X % Y  X.then(Y)
    ====== =========
    '''

    _infix_lookup = {'/': 'fmap', '*': 'ap', '//': 'bind', '%': 'then'}

    @abstractmethod
    def bind[B](self, func: 'C[[A], Monad[B]]') -> 'Monad[B]':
        '''
        Bind: (A -> M[B]) -> M[A] -> M[B]

        Must return a value of the same Monad M and preserve its structure.
        Subclasses must raise an error if func returns a value of a type of a
        different monad.

        Args:
            func (function): Pure function (A -> M[B]).

        Returns:
            Monad[B]: Monad of B.
        '''
        pass

    @classmethod
    @abstractmethod
    def pure[B](cls, data: B) -> 'Monad[B]':
        '''
        Pure: B -> M[B]

        Construct a Monad of B.

        Args:
            data (object): Data to be wrapped.

        Returns:
            Monad[B]: Monad of B.
        '''
        pass

    def ap[B](self, func: 'Applicative[C[[A], B]]') -> 'Monad[B]':
        '''
        Ap: M[A -> B] -> M[A] -> M[B]

        Apply a function inside M to a value inside M.
        The function must be inside the same monad M as self. This method only
        checks that func is a Monad. Subclasses must reject other monads.

        Args:
            func (Monad): Function inside M: M[A -> B].

        Raises:
            TypeError: If func is not a Monad.

        Returns:
            Monad[B]: Monad of B.
        '''
        if not isinstance(func, Monad):
            raise TypeError(f'{func} is not a Monad.')
        return func.bind(self.fmap)

    def fmap[B](self, func: C[[A], B]) -> 'Monad[B]':
        '''
        Functor map: (A -> B) -> M[A] -> M[B]

        Must return a value of the same Monad M and preserve its structure.
        Subclasses should narrow the return type, e.g. Maybe[B].

        Args:
            func (function): Pure function (A -> B).

        Returns:
            Monad[B]: Monad of B.
        '''
        return self.bind(lambda a: self.pure(func(a)))

    def then[B](self, monad: 'Monad[B]') -> 'Monad[B]':
        '''
        Then: M[B] -> M[A] -> M[B]

        Discard the value inside self, but keep its structure, then continue with
        the given monad. The given monad must be the same monad M as self.

        Args:
            monad (Monad): Monad to continue with.

        Returns:
            Monad[B]: Monad of B.
        '''
        return self.bind(lambda _: monad)


class Comonad[A](Functor[A]):
    '''
    Abstract base class of Comonad, narrowed by subclasses.
    Comonad is a comonoid in the category of endofunctors, which are on the
    category of Python types and pure total functions.

    A Comonad W has four parts:

    ======== ============== =============================
    part     implementation signature
    ======== ============== =============================
    objects  subclass       A -> W[A]
    morphism extract        W[A] -> A
    morphism extend         (W[A] -> B) -> (W[A] -> W[B])
    morphism fmap           (A -> B) -> (W[A] -> W[B])
    ======== ============== =============================

    An instance is not a Comonad. It is a value of type W[A].

    Laws every subclass must satisfy:

    ============== ==========================================
    name           law
    ============== ==========================================
    fmap           X.fmap(f) == X.extend( extract ; f )
    left identity  X.extend(extract) == X
    right identity X.extend(f).extract() == f(X)
    associativity  X.extend(f ; g) == X.extend(f).extend(g)
    ============== ==========================================

    Infix operators all have equal precedence, so chains run left to right:

    ===== ===========
    infix method
    ===== ===========
    X / f X.fmap(f)
    X @ f X.extend(f)
    ===== ===========
    '''

    _infix_lookup = {'/': 'fmap', '@': 'extend'}

    @abstractmethod
    def extract(self) -> A:
        '''
        Extract: W[A] -> A

        Extracts value from Comonad.

        Returns:
            object: Value inside Comonad.
        '''
        pass

    @abstractmethod
    def extend[B](self, func: 'C[[Comonad[A]], B]') -> 'Comonad[B]':
        '''
        Extend: (W[A] -> B) -> W[A] -> W[B]

        Args:
            func (function): Comonad to data function.

        Returns:
            Comonad[B]: Comonad of B.
        '''
        pass

    def fmap[B](self, func: C[[A], B]) -> 'Comonad[B]':
        '''
        Functor map: (A -> B) -> W[A] -> W[B]

        Must return a value of the same Comonad W and preserve its structure.
        Subclasses should narrow the return type.

        Args:
            func (function): Pure function (A -> B).

        Returns:
            Comonad[B]: Comonad of B.
        '''
        return self.extend(lambda w: func(w.extract()))


class Bimonad[A](Monad[A], Comonad[A]):
    '''
    Abstract base class of Bimonad, narrowed by subclasses.
    Bimonad is both a Monad and a Comonad on the same endofunctor, with laws that
    make them agree. The endofunctor is on the category of Python types and pure
    total functions.

    A Bimonad Z has seven parts:

    ======== ============== =============================
    part     implementation signature
    ======== ============== =============================
    objects  subclass       A -> Z[A]
    morphism fmap           (A -> B) -> (Z[A] -> Z[B])
    morphism pure           A -> Z[A]
    morphism ap             Z[A -> B] -> (Z[A] -> Z[B])
    morphism bind           (A -> Z[B]) -> (Z[A] -> Z[B])
    morphism extract        Z[A] -> A
    morphism extend         (Z[A] -> B) -> (Z[A] -> Z[B])
    ======== ============== =============================

    An instance is not a Bimonad. It is a value of type Z[A].

    Laws every subclass must satisfy:

    ===================== =================================================
    name                  law
    ===================== =================================================
    composition           X.ap(u ; v) == X.ap(u).ap(v)
    homomorphism          pure(a).ap( pure(f) ) == pure( f(a) )
    identity              X.ap( pure(id) ) == X
    interchange           pure(a).ap(u) == u.ap( pure( f -> f(a) ) )
    ap                    X.ap(u) == u.bind( f -> X.fmap(f) )
    bind left identity    pure(a).bind(f) == f(a)
    bind right identity   X.bind(pure) == X
    bind associativity    X.bind(f ; g) == X.bind(f).bind(g)
    extend left identity  X.extend(extract) == X
    extend right identity X.extend(f).extract() == f(X)
    extend associativity  X.extend(f ; g) == X.extend(f).extend(g)
    fmap ap               X.fmap(f) == X.ap( pure(f) )
    fmap extend           X.fmap(f) == X.extend( extract ; f )
    bind extend           X.bind( f ; pure ) == X.extend( extract ; f )
    pure extract          pure(a).extract() == a
    bind extract          X.bind(f).extract() == f( X.extract() ).extract()
    pure extend           pure(a).extend(f) == pure( f( pure(a) ) )
    ===================== =================================================

    Infix operators all have equal precedence, so chains run left to right:

    ====== ===========
    infix  method
    ====== ===========
    X / f  X.fmap(f)
    X * u  X.ap(u)
    X // f X.bind(f)
    X % Y  X.then(Y)
    X @ f  X.extend(f)
    ====== ===========
    '''

    _infix_lookup = {
        '/': 'fmap',
        '*': 'ap',
        '//': 'bind',
        '%': 'then',
        '@': 'extend',
    }

    @classmethod
    @abstractmethod
    def pure[B](cls, data: B) -> 'Bimonad[B]':
        '''
        Pure: B -> Z[B]

        Construct a Bimonad of B.

        Args:
            data (object): Data to be wrapped.

        Returns:
            Bimonad[B]: Bimonad of B.
        '''
        pass

    @abstractmethod
    def bind[B](self, func: 'C[[A], Monad[B]]') -> 'Bimonad[B]':
        '''
        Bind: (A -> Z[B]) -> Z[A] -> Z[B]

        Must return a value of the same Bimonad Z and preserve its structure.
        Subclasses must raise an error if func returns a value of a type of a
        different monad.

        Args:
            func (function): Pure function (A -> Z[B]).

        Returns:
            Bimonad[B]: Bimonad of B.
        '''
        pass

    @abstractmethod
    def extend[B](self, func: 'C[[Comonad[A]], B]') -> 'Bimonad[B]':
        '''
        Extend: (Z[A] -> B) -> Z[A] -> Z[B]

        Args:
            func (function): Bimonad to data function.

        Returns:
            Bimonad[B]: Bimonad of B.
        '''
        pass

    def ap[B](self, func: 'Applicative[C[[A], B]]') -> 'Bimonad[B]':
        '''
        Ap: Z[A -> B] -> Z[A] -> Z[B]

        Apply a function inside Z to a value inside Z.
        The function must be inside the same bimonad Z as self. This method only
        checks that func is a Bimonad. Subclasses must reject other Bimonads.

        Args:
            func (Bimonad): Function inside Z: Z[A -> B].

        Raises:
            TypeError: If func is not a Bimonad.

        Returns:
            Bimonad[B]: Bimonad of B.
        '''
        if not isinstance(func, Bimonad):
            raise TypeError(f'{func} is not a Bimonad.')
        return func.bind(self.fmap)

    def fmap[B](self, func: C[[A], B]) -> 'Bimonad[B]':
        '''
        Functor map: (A -> B) -> Z[A] -> Z[B]

        Must return a value of the same Bimonad Z and preserve its structure.
        Subclasses should narrow the return type.

        Args:
            func (function): Pure function (A -> B).

        Returns:
            Bimonad[B]: Bimonad of B.
        '''
        return self.bind(lambda a: self.pure(func(a)))

    def then[B](self, monad: 'Monad[B]') -> 'Bimonad[B]':
        '''
        Then: Z[B] -> Z[A] -> Z[B]

        Discard the value inside self, but keep its structure, then continue with
        the given bimonad. The given bimonad must be the same bimonad Z as self.

        Args:
            monad (Bimonad): Bimonad to continue with.

        Returns:
            Bimonad[B]: Bimonad of B.
        '''
        return self.bind(lambda _: monad)
