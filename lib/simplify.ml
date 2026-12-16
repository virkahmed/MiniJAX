(* ============================================================================
   simplify.ml -- rewrite a program, same meaning, smaller.
   Must hold: eval env (simplify e) = eval env e

   Bottom-up, one pass is enough:
     - constant folding: an op whose inputs are all constants becomes a constant
     - --x -> x
   We do NOT rewrite x * 0 -> 0: false for floats (nan * 0 = nan), and the
   zero would also need x's shape.
   ============================================================================ *)

open Expr


let rec simplify (e : expr) : expr =
  match e with
  | Const _ | Var _ -> e
  | Binop (op, a, b) -> (
      match (simplify a, simplify b) with
      | Const x, Const y -> Const (Eval.apply_binop op x y)
      | a', b' -> Binop (op, a', b'))
  | Unop (op, a) -> (
      match (op, simplify a) with
      | _, Const x -> Const (Eval.apply_unop op x)
      | Neg, Unop (Neg, x) -> x
      | _, a' -> Unop (op, a'))
  | Let (x, e1, e2) -> Let (x, simplify e1, simplify e2)
