(* ============================================================================
   optim.ml -- training by plain gradient descent.

   Each epoch: one reverse-mode pass gives the loss and dloss/dparam for every
   parameter; then every parameter takes a step  p <- p - lr * grad.
   ============================================================================ *)

module T = Tensor

(* One gradient-descent step. Returns the loss BEFORE the step and the new params. *)
let step ~(lr : float) (loss : Expr.expr) (params : Eval.env) : float * Eval.env =
  let value, grads = Reverse.grad_all params loss in
  let params' =
    List.map (fun (x, p) -> (x, T.sub p (T.scale lr (List.assoc x grads)))) params
  in
  (T.to_float value, params')

(* Run [epochs] steps from [init]; print the loss every [log_every] epochs
   (and after the last one). Returns the trained parameters. *)
let train ~(epochs : int) ~(lr : float) ?(log_every = 0) (loss : Expr.expr)
    (init : Eval.env) : Eval.env =
  let log epoch l = Printf.printf "  epoch %5d  loss %.6f\n%!" epoch l in
  let rec go epoch params =
    if epoch >= epochs then (
      if log_every > 0 then log epoch (T.to_float (Eval.eval params loss));
      params)
    else
      let l, params' = step ~lr loss params in
      if log_every > 0 && epoch mod log_every = 0 then log epoch l;
      go (epoch + 1) params'
  in
  go 0 init
