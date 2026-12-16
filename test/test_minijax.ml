(* test_minijax.ml -- run with: dune test *)

open Minijax
open Expr

let failures = ref 0

let check name ok =
  if not ok then incr failures;
  Printf.printf "%-55s %s\n" name (if ok then "ok" else "FAIL")

let close a b = Float.abs (a -. b) <= 1e-4 *. (1. +. Float.abs a +. Float.abs b)

let tensors_close (a : Tensor.t) (b : Tensor.t) =
  Tensor.same_shape a b && List.for_all2 (List.for_all2 close) a.data b.data

  
(* Numerical gradient: nudge each entry of parameter [name] by +-h. *)
let finite_diff_grad (env : Eval.env) (e : expr) (name : string) : Tensor.t =
  let h = 1e-6 in
  let w = List.assoc name env in
  let loss_with i j d =
    let w' = Tensor.mapi (fun i' j' x -> if i = i' && j = j' then x +. d else x) w in
    Tensor.to_float (Eval.eval ((name, w') :: List.remove_assoc name env) e)
  in
  Tensor.mapi (fun i j _ -> (loss_with i j h -. loss_with i j (-.h)) /. (2. *. h)) w

let raises_shape_error f =
  match f () with _ -> false | exception Tensor.Shape_error _ -> true

let grad_check name env e =
  let _, grads = Reverse.grad_all env e in
  check (name ^ ": reverse = finite differences")
    (List.for_all (fun (x, g) -> tensors_close g (finite_diff_grad env e x)) grads);
  check (name ^ ": simplify is sound")
    (tensors_close (Eval.eval env (Simplify.simplify e)) (Eval.eval env e));
  check (name ^ ": compile is sound")
    (tensors_close (Compile.compile e env) (Eval.eval env e))

let () =
  (* ---- tensors ---- *)
  let a = Tensor.make [ [ 1.; 2. ]; [ 3.; 4. ] ] in
  check "matmul 2x2 . 2x1"
    (tensors_close (Tensor.matmul a (Tensor.column [ 5.; 6. ])) (Tensor.column [ 17.; 39. ]));
  check "transpose 2x2"
    (tensors_close (Tensor.transpose a) (Tensor.make [ [ 1.; 3. ]; [ 2.; 4. ] ]));
  check "sum" (close (Tensor.to_float (Tensor.sum a)) 10.);
  check "make rejects ragged rows" (raises_shape_error (fun () -> Tensor.make [ [ 1. ]; [ 1.; 2. ] ]));

  (* ---- shapes ---- *)
  check "shape_of rejects 2x2 @ 3x1"
    (raises_shape_error (fun () ->
         Shape.shape_of [ ("A", (2, 2)); ("x", (3, 1)) ] (Var "A" @: Var "x")));
  check "shape_of xor loss is 1x1"
    (Shape.shape_of (Shape.env_of Models.xor_init) Models.xor_loss = (1, 1));

  (* ---- gradients ---- *)
  let s x = Tensor.scalar x in
  let env1 = [ ("x", s 0.7); ("y", s 1.3) ] in
  (* your hand derivation: dz/dx = y + exp x, dz/dy = x *)
  let z = (Var "x" *: Var "y") +: exp (Var "x") in
  let _, g = Reverse.grad_all env1 z in
  check "z = x*y + exp x: dz/dx = y + exp x"
    (close (Tensor.to_float (List.assoc "x" g)) (1.3 +. Stdlib.exp 0.7));
  check "z = x*y + exp x: dz/dy = x" (close (Tensor.to_float (List.assoc "y" g)) 0.7);
  grad_check "x*y + exp x" env1 z;
  grad_check "let a = x*y in a*a + a" env1 (Let ("a", Var "x" *: Var "y", (Var "a" *: Var "a") +: Var "a"));
  grad_check "log x / y - x^y" env1 ((log (Var "x") /: Var "y") -: (Var "x" ^: Var "y"));
  let envm = [ ("A", a); ("x", Tensor.column [ 0.5; -1. ]) ] in
  grad_check "sum (sigmoid (A @ x))" envm (sum (sigmoid (Var "A" @: Var "x")));
  grad_check "sum (transpose A @ A)" envm (sum (transpose (Var "A") @: Var "A"));
  grad_check "xor loss" Models.xor_init Models.xor_loss;
  grad_check "linear loss" [ ("W", s 0.3); ("b", s (-0.2)) ]
    (Models.linear_loss [ 0.; 1.; 2. ] [ 1.; 3.; 5. ]);

  if !failures > 0 then (Printf.printf "\n%d FAILED\n" !failures; exit 1)
  else print_endline "\nall checks passed"
