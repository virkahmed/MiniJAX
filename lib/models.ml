(* ============================================================================
   models.ml -- models as OCaml functions that BUILD exprs.

   The whole dataset is one matrix, one data point per COLUMN, so a model is
   written once for the batch (like JAX's vmap) instead of once per point.

   Bias trick: b is (k x 1) but the batch is (k x N). Since map2 needs equal
   shapes, we "broadcast" with a matmul:  b @ ones(1 x N)  gives (k x N).
   ============================================================================ *)

open Expr

let ones_row (n : int) : expr = Const (Tensor.fill 1 n 1.)

(* mean of squared error: sum((pred - y)^2) / N, with the difference shared *)
let mse (pred : expr) (y : expr) (n : int) : expr =
  Let ("diff", pred -: y, sum (Var "diff" *: Var "diff")) /: scalar (float_of_int n)

(* ---- Linear regression: pred = W @ X + b @ ones ------------------------- *)
(* W : 1x1, b : 1x1, X : 1xN, Y : 1xN *)

let linear_predict (x : expr) (n : int) : expr =
  (Var "W" @: x) +: (Var "b" @: ones_row n)

let linear_loss (xs : float list) (ys : float list) : expr =
  let n = List.length xs in
  mse (linear_predict (Const (Tensor.row xs)) n) (Const (Tensor.row ys)) n

let linear_init : Eval.env = [ ("W", Tensor.scalar 0.); ("b", Tensor.scalar 0.) ]

(* ---- XOR: a 2-2-1 network ------------------------------------------------ *)
(* W1 : 2x2, b1 : 2x1, W2 : 1x2, b2 : 1x1, X : 2xN, Y : 1xN *)

let xor_predict (x : expr) (n : int) : expr =
  let hidden = sigmoid ((Var "W1" @: x) +: (Var "b1" @: ones_row n)) in
  sigmoid ((Var "W2" @: hidden) +: (Var "b2" @: ones_row n))

let xor_x = Tensor.make [ [ 0.; 0.; 1.; 1. ]; [ 0.; 1.; 0.; 1. ] ]   (* 4 columns *)
let xor_y = Tensor.row [ 0.; 1.; 1.; 0. ]

let xor_loss : expr = mse (xor_predict (Const xor_x) 4) (Const xor_y) 4

(* Rows of W1 must differ, or both hidden neurons learn the same thing. *)
let xor_init : Eval.env =
  [ ("W1", Tensor.make [ [ 0.5; -0.4 ]; [ -0.3; 0.6 ] ]);
    ("b1", Tensor.column [ 0.1; -0.2 ]);
    ("W2", Tensor.make [ [ 0.7; -0.5 ] ]);
    ("b2", Tensor.scalar 0.05) ]

    