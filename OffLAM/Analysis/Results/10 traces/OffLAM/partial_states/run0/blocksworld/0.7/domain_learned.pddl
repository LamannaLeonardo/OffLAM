(define (domain blocks)
(:requirements)
(:types
	block
)
(:predicates
	(on ?param_1 - block ?param_2 - block)
	(ontable ?param_1 - block)
	(clear ?param_1 - block)
	(handempty)
	(holding ?param_1 - block)
)


(:action pick-up
:parameters (?param_1 - block)
:precondition	(and (handempty)
(clear ?param_1)
(ontable ?param_1)
)
:effect	(and (holding ?param_1)
(not (handempty))
(not (clear ?param_1))
(not (ontable ?param_1))
)
)


(:action put-down
:parameters (?param_1 - block)
:precondition	(and (holding ?param_1)
)
:effect	(and (handempty)
(clear ?param_1)
(ontable ?param_1)
(not (holding ?param_1))
)
)


(:action stack
:parameters (?param_1 - block ?param_2 - block)
:precondition	(and (clear ?param_2)
(holding ?param_1)
)
:effect	(and (handempty)
(clear ?param_1)
(on ?param_1 ?param_2)
(not (clear ?param_2))
(not (holding ?param_1))
)
)


(:action unstack
:parameters (?param_1 - block ?param_2 - block)
:precondition	(and (handempty)
(clear ?param_1)
(on ?param_1 ?param_2)
)
:effect	(and (holding ?param_1)
(clear ?param_2)
(not (handempty))
(not (clear ?param_1))
(not (on ?param_1 ?param_2))
)
)



)