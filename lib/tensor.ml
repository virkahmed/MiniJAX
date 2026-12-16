type t = { 
  rows : int;
  cols : int;
  data : float list list
}


exception Shape_error of string
let shape_err str = raise (Shape_error str)

(* printf-style: shape_error "bad %s" x *)
let shape_error fmt = Printf.ksprintf shape_err fmt
let make (data : float list list) : t = 
  match data with 
  | [] -> shape_err "no rows"
  | first :: _ -> 
    let cols = List.length first in 
    if cols = 0 then shape_err "empty row"
    else 
      if not (List.for_all (fun r -> List.length r = cols) data) then 
        shape_err "mismatching rows"
      else 
      {rows = List.length data; cols; data}



let scalar (x : float) : t = make ([[x]])
let column (xs : float list) : t = make (List.map (fun x -> [ x ]) xs )
let row (xs : float list) : t = make [ xs ]


let shape_string (a : t) : string = Printf.sprintf "%dx%d" a.rows a.cols
let same_shape (a : t) (b : t) : bool = a.rows = b.rows && a.cols = b.cols

let to_string (a : t) : string = 
  a.data 
  |> List.map (fun row -> String.concat " " (List.map (Printf.sprintf "%8.4f") row))
  |> String.concat "\n"


let to_float (a : t) : float = 
  match a.data with
  | [[x]] -> x
  | _ -> shape_err "expected 1x1"



  (* builds a tensor of (r,c) where every entry is x*)
let fill (r : int) (c : int) (x : float) : t =
  let rec fill_aux r x xs = 
    match r with 
    | 0 -> xs
    | _ -> fill_aux (r-1) (x) (x::xs)
  in let row = fill_aux c x [] in
  let data = fill_aux r row [] in
  make (data)


let map (f : float -> float) (a : t) : t =
  { a with data = List.map (List.map f) a.data }

(* like map, but f also gets the (row, col) index of each entry *)
let mapi (f : int -> int -> float -> float) (a : t) : t =
  { a with data = List.mapi (fun i row -> List.mapi (fun j x -> f i j x) row) a.data }

let map2 (f : float -> float -> float) (a : t) (b : t) : t =
  if not (a.rows = b.rows && a.cols = b.cols) then
    shape_err
      (Printf.sprintf "map2: %dx%d vs %dx%d (shapes differ)" a.rows a.cols b.rows b.cols)
  else { a with data = List.map2 (List.map2 f) a.data b.data }

let sum (a : t) : t =
  scalar (List.fold_left (fun acc r -> List.fold_left ( +. ) acc r) 0. a.data)
(* row 1 -> col 1 @ 2 *)
let transpose (a : t) : t =
  let rec aux rows acc =
    match rows with
    | [] -> List.map List.rev acc
    | row :: rest -> aux rest (List.map2 (fun col x -> x :: col) acc row)
  in
  let empty_cols = List.map (fun _ -> []) (List.hd a.data) in
  make (aux a.data empty_cols)

(* for (i,j) = row i of a * col j of b*)
let dot (xs : float list) (ys : float list) : float =
  List.fold_left2 (fun acc x y -> acc +. (x *. y)) 0. xs ys

let matmul (a : t) (b : t) : t =
  if a.cols <> b.rows then
    shape_err
      (Printf.sprintf "matmul: %dx%d times %dx%d (inner sizes differ)"
         a.rows a.cols b.rows b.cols)
  else
    let b_cols = (transpose b).data in   (* columns of b, as rows *)
    make (List.map (fun row -> List.map (fun col -> dot row col) b_cols) a.data)


let add a b = map2 ( +. ) a b
let sub a b = map2 ( -. ) a b
let mul a b = map2 ( *. ) a b 
let div a b = map2 ( /. ) a b
let neg a = map (fun x -> -.x) a
let scale (k : float) a = map (fun x -> k *. x) a