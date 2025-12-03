#lang racket
(require net/url)

(define (fetch-url url-string)
  (port->string (get-pure-port (string->url url-string))))

(define (split-string str delim)
  (regexp-split (regexp-quote delim) str))

(define (parse-csv text)
  (filter (lambda (row) (> (length row) 1))
          (map (lambda (line) (split-string line ","))
               (split-string (string-trim text) "\n"))))

(define (string->number-safe s)
  (string->number (string-trim s)))

(define (dot v1 v2)
  (if (null? v1)
      0
      (+ (* (car v1) (car v2))
         (dot (cdr v1) (cdr v2)))))

(define (add-vectors v1 v2)
  (if (null? v1)
      '()
      (cons (+ (car v1) (car v2))
            (add-vectors (cdr v1) (cdr v2)))))

(define (scale scalar v)
  (if (null? v)
      '()
      (cons (* scalar (car v))
            (scale scalar (cdr v)))))

(define (zeros n)
  (if (= n 0)
      '()
      (cons 0.0 (zeros (- n 1)))))

(define (vector-len v)
  (if (null? v)
      0
      (+ 1 (vector-len (cdr v)))))

(define (mean lst)
  (/ (apply + lst) (length lst)))

(define (std lst)
  (let* ((m (mean lst))
         (squared-diffs (map (lambda (x) (expt (- x m) 2)) lst)))
    (sqrt (/ (apply + squared-diffs) (length lst)))))

(define (column data idx)
  (map (lambda (row) (list-ref row idx)) data))

(define (standardize-column col)
  (let ((m (mean col))
        (s (std col)))
    (map (lambda (x) (/ (- x m) s)) col)))

(define (transpose lists)
  (apply map list lists))

(define (standardize-features features)
  (transpose (map standardize-column (transpose features))))

(define (net-input x w b)
  (+ (dot x w) b))

(define (sign z)
  (if (>= z 0) 1 -1))

(define (predict-one x w b)
  (sign (net-input x w b)))

(define (correct? x y w b)
  (= (predict-one x w b) y))

(define (find-mistake data w b)
  (cond ((null? data) #f)
        ((correct? (caar data) (cadar data) w b)
         (find-mistake (cdr data) w b))
        (else (car data))))

(define (good-enough? data w b)
  (not (find-mistake data w b)))

(define (improve w b x y eta)
  (list (add-vectors w (scale (* eta y) x))
        (+ b (* eta y))))

(define (count-mistakes data w b)
  (if (null? data)
      0
      (+ (if (correct? (caar data) (cadar data) w b) 0 1)
         (count-mistakes (cdr data) w b))))

(define (perceptron-iter data w b eta history)
  (let* ((mistakes (count-mistakes data w b))
         (history-new (append history (list mistakes))))
    (if (= mistakes 0)
        (list w b history-new)
        (let* ((mistake (find-mistake data w b))
               (x (car mistake))
               (y (cadr mistake))
               (improved (improve w b x y eta)))
          (perceptron-iter data
                           (car improved)
                           (cadr improved)
                           eta
                           history-new)))))

(define (perceptron data eta)
  (let ((n-features (vector-len (caar data))))
    (perceptron-iter data (zeros n-features) 0.0 eta '())))

(define (accuracy data w b)
  (exact->inexact (/ (- (length data) (count-mistakes data w b))
                     (length data))))

(define (load-iris)
  (printf "Fetching Iris dataset...~n")
  (let* ((url "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data")
         (text (fetch-url url))
         (rows (parse-csv text))
         (first-100 (take rows 100))
         (features (map (lambda (row)
                          (list (string->number-safe (list-ref row 0))
                                (string->number-safe (list-ref row 2))))
                        first-100))
         (labels (map (lambda (row)
                        (if (string-contains? (list-ref row 4) "setosa") -1 1))
                      first-100))
         (features-std (standardize-features features))
         (data (map list features-std labels)))
    data))

(define (run)
  (let* ((data (load-iris))
         (result (perceptron data 1.0))
         (w (car result))
         (b (cadr result))
         (history (caddr result)))
    (printf "~n")
    (printf "weights:  ~a~n" (map (lambda (x) (/ (round (* x 100)) 100)) w))
    (printf "bias:     ~a~n" b)
    (printf "updates:  ~a~n" (- (length history) 1))
    (printf "history:  ~a~n" history)
    (printf "accuracy: ~a~n" (accuracy data w b))))

(run)



