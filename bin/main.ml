(* main.ml -- demos. Run with: dune exec bin/main.exe *)

open Minijax

let time f =
  let t0 = Sys.time () in
  let r = f () in
  (r, Sys.time () -. t0)

  
let () =
  print_endline "=== Linear regression (data from y = 2x + 1) ===";
  let xs = [ 0.; 1.; 2.; 3.; 4. ] in
  let loss = Models.linear_loss xs (List.map (fun x -> (2. *. x) +. 1.) xs) in
  Printf.printf "loss program: %s\n" (Expr.to_string loss);
  let p = Optim.train ~epochs:1000 ~lr:0.02 ~log_every:250 loss Models.linear_init in
  Printf.printf "  learned W = %.4f, b = %.4f\n\n"
    (Tensor.to_float (List.assoc "W" p)) (Tensor.to_float (List.assoc "b" p));

  print_endline "=== XOR network (2-2-1) ===";
  ignore (Shape.shape_of (Shape.env_of Models.xor_init) Models.xor_loss);
  Printf.printf "loss program has %d nodes; shapes check out\n" (Expr.size Models.xor_loss);
  let p =
    Optim.train ~epochs:5000 ~lr:2.0 ~log_every:1000 Models.xor_loss Models.xor_init
  in
  let out = Eval.eval p (Models.xor_predict (Expr.Const Models.xor_x) 4) in
  Printf.printf "  inputs  (columns):\n%s\n" (Tensor.to_string Models.xor_x);
  Printf.printf "  network output:\n%s\n\n" (Tensor.to_string out);

  print_endline "=== eval vs. compile (XOR loss, 2000 runs) ===";
  let compiled = Compile.compile Models.xor_loss in
  let _, te = time (fun () -> for _ = 1 to 2000 do ignore (Eval.eval p Models.xor_loss) done) in
  let _, tc = time (fun () -> for _ = 1 to 2000 do ignore (compiled p) done) in
  Printf.printf "  eval %.3fs   compile %.3fs\n" te tc
