(* ============================================================================
   compile.ml -- walk the expr ONCE and return an OCaml closure.

   eval re-matches on every node every time it runs. compile does the
   matching once; the closure it returns only calls Tensor functions.
   ============================================================================ *)

open Expr

let rec compile (e : expr) : Eval.env -> Tensor.t =
  match e with
  | Const c -> fun _ -> c
  | Var x -> fun env -> Eval.lookup env x
  | Binop (op, a, b) ->
      let fa = compile a and fb = compile b in
      fun env -> Eval.apply_binop op (fa env) (fb env)
  | Unop (op, a) ->
      let fa = compile a in
      fun env -> Eval.apply_unop op (fa env)
  | Let (x, e1, e2) ->
      let f1 = compile e1 and f2 = compile e2 in
      fun env -> f2 ((x, f1 env) :: env)

      