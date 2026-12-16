open Expr
module T = Tensor

type grads = (string * T.t) list

type node = {
  value : T.t;
  needs_grad : bool;                        (* depends on some variable? *)
  inputs : (int * (T.t -> T.t)) list;       (* input index, G -> contribution *)
}

let local_binop (op : binop) (va : T.t) (vb : T.t) (vc : T.t) :
    (T.t -> T.t) * (T.t -> T.t) =
  match op with
  | Add -> ((fun g -> g), fun g -> g)
  | Sub -> ((fun g -> g), T.neg)
  | Mul -> ((fun g -> T.mul g vb), fun g -> T.mul g va)
  | Div ->
      ( (fun g -> T.div g vb),
        fun g -> T.neg (T.div (T.mul g va) (T.mul vb vb)) )
  | Pow ->
      ( (fun g ->
          T.mul g (T.map2 (fun a b -> b *. Float.pow a (b -. 1.)) va vb)),
        fun g -> T.mul g (T.map2 (fun a c -> Stdlib.log a *. c) va vc) )
  | MatMul -> ((fun g -> T.matmul g (T.transpose vb)), fun g -> T.matmul (T.transpose va) g)

  
let local_unop (op : unop) (va : T.t) (vc : T.t) : T.t -> T.t =
  match op with
  | Neg -> T.neg
  | Exp -> fun g -> T.mul g vc
  | Log -> fun g -> T.div g va
  | Sum -> fun g -> T.fill va.rows va.cols (T.to_float g)
  | Transpose -> T.transpose
  | Sigmoid -> fun g -> T.mul g (T.map (fun s -> s *. (1. -. s)) vc)

let grad_all (env : Eval.env) (e : expr) : T.t * grads =
  (* ---- the tape: a growable store of nodes, indexed 0, 1, 2, ... ---- *)
  let tape : (int, node) Hashtbl.t = Hashtbl.create 64 in
  let count = ref 0 in
  let push node =
    Hashtbl.replace tape !count node;
    incr count;
    !count - 1
  in
  let get i = Hashtbl.find tape i in
  let var_node : (string, int) Hashtbl.t = Hashtbl.create 8 in

  (* ---- 1. forward pass: returns the index of e's node ---- *)
  let rec forward (scope : (string * int) list) (e : expr) : int =
    match e with
    | Const c -> push { value = c; needs_grad = false; inputs = [] }
    | Var x -> (
        match List.assoc_opt x scope with
        | Some i -> i                                   (* Let-bound: shared *)
        | None -> (
            match Hashtbl.find_opt var_node x with
            | Some i -> i                               (* seen before: shared *)
            | None ->
                let i = push { value = Eval.lookup env x; needs_grad = true; inputs = [] } in
                Hashtbl.add var_node x i;
                i))
    | Let (x, e1, e2) ->
        let i = forward scope e1 in
        forward ((x, i) :: scope) e2
    | Binop (op, a, b) ->
        let ia = forward scope a and ib = forward scope b in
        let na = get ia and nb = get ib in
        let vc = Eval.apply_binop op na.value nb.value in
        let fa, fb = local_binop op na.value nb.value vc in
        let inputs =
          (if na.needs_grad then [ (ia, fa) ] else [])
          @ if nb.needs_grad then [ (ib, fb) ] else []
        in
        push { value = vc; needs_grad = inputs <> []; inputs }
    | Unop (op, a) ->
        let ia = forward scope a in
        let na = get ia in
        let vc = Eval.apply_unop op na.value in
        let inputs = if na.needs_grad then [ (ia, local_unop op na.value vc) ] else [] in
        push { value = vc; needs_grad = inputs <> []; inputs }
  in
  let out = forward [] e in
  let value = (get out).value in
  if value.rows <> 1 || value.cols <> 1 then
    T.shape_error "grad_all: output must be 1x1, got %s" (T.shape_string value);

  (* ---- 2. backward pass ---- *)
  let adj : T.t option array = Array.make !count None in
  adj.(out) <- Some (T.scalar 1.);
  for i = !count - 1 downto 0 do
    match adj.(i) with
    | None -> ()
    | Some g ->
        List.iter
          (fun (j, f) ->
            let c = f g in
            adj.(j) <- Some (match adj.(j) with None -> c | Some a -> T.add a c))
          (get i).inputs
  done;

  (* ---- 3. read off one gradient per variable (zeros if unused) ---- *)
  let grads =
    List.map
      (fun (x, (v : T.t)) ->
        let zero = T.fill v.rows v.cols 0. in
        match Hashtbl.find_opt var_node x with
        | Some i -> (x, Option.value adj.(i) ~default:zero)
        | None -> (x, zero))
      env
  in
  (value, grads)
