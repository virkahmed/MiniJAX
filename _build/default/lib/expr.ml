(* ============================================================================
   expr.ml -- the intermediate language (our "jaxpr"), over 2D tensors
   ============================================================================ *)

type binop =
  | Add     (* elementwise, same shape *)
  | Sub     (* elementwise, same shape *)
  | Mul     (* elementwise, same shape *)
  | Div     (* elementwise, same shape *)
  | Pow     (* elementwise, same shape *)
  | MatMul  (* (m x n) . (n x p) -> (m x p) *)

type unop =
  | Neg
  | Exp
  | Log
  | Sum        (* any shape -> 1 x 1 *)
  | Transpose  (* (m x n) -> (n x m) *)
  | Sigmoid    (* elementwise 1 / (1 + exp(-x)) *)

type expr =
  | Const of Tensor.t
  | Var of string
  | Binop of binop * expr * expr
  | Unop of unop * expr
  | Let of string * expr * expr   (* let x = e1 in e2 *)

(* ------------------------------------------------------------ printing -- *)

let string_of_binop (op : binop) : string =
  match op with
  | Add -> "+"
  | Sub -> "-"
  | Mul -> "*"
  | Div -> "/"
  | Pow -> "^"
  | MatMul -> "@"

let string_of_unop (op : unop) : string =
  match op with
  | Neg -> "-"
  | Exp -> "exp"
  | Log -> "log"
  | Sum -> "sum"
  | Transpose -> "transpose"
  | Sigmoid -> "sigmoid"

(* Constants print as their value if 1x1, otherwise just their shape. *)
let string_of_const (c : Tensor.t) : string =
  if c.rows = 1 && c.cols = 1 then Printf.sprintf "%g" (Tensor.to_float c)
  else Printf.sprintf "<%dx%d>" c.rows c.cols

let rec to_string (e : expr) : string =
  match e with
  | Const c -> string_of_const c
  | Var x -> x
  | Binop (op, a, b) ->
      Printf.sprintf "(%s %s %s)" (to_string a) (string_of_binop op) (to_string b)
  | Unop (Neg, a) -> Printf.sprintf "-(%s)" (to_string a)
  | Unop (op, a) -> Printf.sprintf "%s(%s)" (string_of_unop op) (to_string a)
  | Let (x, e1, e2) ->
      Printf.sprintf "(let %s = %s in %s)" x (to_string e1) (to_string e2)

(* Number of nodes in the tree. *)
let rec size (e : expr) : int =
  match e with
  | Const _ | Var _ -> 1
  | Binop (_, a, b) -> 1 + size a + size b
  | Unop (_, a) -> 1 + size a
  | Let (_, e1, e2) -> 1 + size e1 + size e2

(* ------------------------------------------------------------- helpers -- *)
(* Infix operators so models read like math:  w @: x +: b                   *)

let ( +: ) a b = Binop (Add, a, b)
let ( -: ) a b = Binop (Sub, a, b)
let ( *: ) a b = Binop (Mul, a, b)
let ( /: ) a b = Binop (Div, a, b)
let ( ^: ) a b = Binop (Pow, a, b)
let ( @: ) a b = Binop (MatMul, a, b)

let scalar (x : float) : expr = Const (Tensor.scalar x)
let neg e = Unop (Neg, e)
let exp e = Unop (Exp, e)
let log e = Unop (Log, e)
let sum e = Unop (Sum, e)
let transpose e = Unop (Transpose, e)

(* sigmoid z = 1 / (1 + exp(-z)), elementwise, as a primitive. *)
let sigmoid e = Unop (Sigmoid, e)
