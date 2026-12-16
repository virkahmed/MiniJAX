open Expr

type shape = int * int
type shape_env = (string * shape) list

let show (r, c) = Printf.sprintf "%dx%d" r c

let rec shape_of (env : shape_env) (e : expr) : shape =
  match e with
  | Const c -> (c.rows, c.cols)
  | Var x -> (
      match List.assoc_opt x env with
      | Some s -> s
      | None -> Tensor.shape_error "unbound variable %s" x)
  | Binop (MatMul, a, b) ->
      let ((m, n) as sa) = shape_of env a and ((n', p) as sb) = shape_of env b in
      if n <> n' then Tensor.shape_error "%s @ %s: inner sizes differ" (show sa) (show sb)
      else (m, p)
  | Binop (op, a, b) ->
      let sa = shape_of env a and sb = shape_of env b in
      if sa <> sb then
        Tensor.shape_error "%s %s %s: shapes differ" (show sa) (string_of_binop op) (show sb)
      else sa
  | Unop (Sum, a) ->
      ignore (shape_of env a);
      (1, 1)
  | Unop (Transpose, a) ->
      let r, c = shape_of env a in
      (c, r)
  | Unop (_, a) -> shape_of env a
  | Let (x, e1, e2) -> shape_of ((x, shape_of env e1) :: env) e2

  
(* Shapes of the parameters in a value environment. *)
let env_of (env : Eval.env) : shape_env =
  List.map (fun (x, (t : Tensor.t)) -> (x, (t.rows, t.cols))) env