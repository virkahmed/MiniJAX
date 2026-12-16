(* ============================================================================
   eval.ml -- the interpreter: each case is one Tensor function
   ============================================================================ *)

open Expr

type env = (string * Tensor.t) list

let lookup (env : env) (x : string) : Tensor.t =
  match List.assoc_opt x env with
  | Some v -> v
  | None -> failwith ("unbound variable: " ^ x)

let apply_binop (op : binop) (a : Tensor.t) (b : Tensor.t) : Tensor.t =
  match op with
  | Add -> Tensor.map2 ( +. ) a b
  | Sub -> Tensor.map2 ( -. ) a b
  | Mul -> Tensor.map2 ( *. ) a b
  | Div -> Tensor.map2 ( /. ) a b
  | Pow -> Tensor.map2 ( ** ) a b
  | MatMul -> Tensor.matmul a b

let apply_unop (op : unop) (a : Tensor.t) : Tensor.t =
  match op with
  | Neg -> Tensor.map (fun x -> -.x) a
  | Exp -> Tensor.map Stdlib.exp a
  | Log -> Tensor.map Stdlib.log a
  | Sum -> Tensor.sum a
  | Transpose -> Tensor.transpose a
  | Sigmoid -> Tensor.map (fun x -> 1. /. (1. +. Stdlib.exp (-.x))) a

let rec eval (env : env) (e : expr) : Tensor.t =
  match e with
  | Const c -> c
  | Var x -> lookup env x
  | Binop (op, a, b) -> apply_binop op (eval env a) (eval env b)
  | Unop (op, a) -> apply_unop op (eval env a)
  | Let (x, e1, e2) ->
      (* evaluate e1 ONCE, then evaluate e2 with x bound to its value *)
      let v = eval env e1 in
      eval ((x, v) :: env) e2
