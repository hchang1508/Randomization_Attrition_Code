
import os

import numpy as np

from .A_master_continuous_Step1_pretest import Step1_pretest_na_grid_fast
from .A_master_continuous_Step2_heuristic_decision_and_asymptotics import step2_heuristic_decision_and_asymptotics
from .A_master_continuous_Step3_upper_bound_p_value import step3_upper_bound_p_value


class RI_attrition:

    def __init__(self,n,n1,direction=None):

        self.n = n #number of units
        self.n1 = n1 #number of treated units
        self.n0 = n-n1 #number of control units
        self.direction = direction #direction of attrition, 'r1>=r0' means the response rate under treatment is higher than or equal to that under control, 'r1<=r0' means the response rate under treatment is lower than or equal to that under control
        if self.direction is None:
            print('The direction of attrition is not specified: randomization test will test both directions')
        elif self.direction not in ['r1>=r0', 'r1<=r0']:
            raise ValueError('The direction of attrition should be either "r1>=r0" or "r1<=r0"')
        elif self.direction == 'r1>=r0':
            print('Maintained monotonicity direction is r1>=r0: if units respond under control, they will also respond under treatment')
        else:
            print('Maintained monotonicity direction is r1<=r0: if units respond under treatment, they will also respond under control')

        #################################################
        ######initialize other attributes to None########
        #################################################
        self.y1 = None #potential outcome under treatment
        self.y0 = None #potential outcome under control
        self.r1 = None #response indicator under treatment
        self.r0 = None #response indicator under control
        self.x = None #covariates
        self.ar_ate = None #the true ATE for the observed data
        self.D = None #treatment assignment
        self.y_obs = None #observed outcome
        self.r_obs = None #observed response indicator
        self.na1 = None #number of possible always reporters in the treated group
        self.na0 = None #number of always reporters in the control group
        self.na_grid = None #numbers of possible always reporters in the treated group
        self.y_treat = None #observed outcome for treated group
        self.y_control = None #observed outcome for control group
        self.yx_treat = None #observed outcome and covariates for treated group
        self.yx_control = None #observed outcome and covariates for control group
        self.Rej = None #whether to reject the null hypothesis based on the heuristic randomization test
        self.Asy_Rej = None #whether to reject the null hypothesis based on the asym
        
        #################################################
        ######randomization inference attributes#########
        #################################################
        
        self.tau = 0 #constant effect assumption
        self.balance_type = 2 #always-reporter balance term in the test statistic: 0 = none, 1 = two-sided, 2 = one-sided (negative imbalance only)
        self.num_sim_draws=1000 #Monte Carlo re-randomization draws for the Step-1 pretest
        self.seed = None #seed for the Monte Carlo draws (Steps 1 and 3)
        self.sig_level = 0.05 #overall significance level alpha
        self.pretest_sig_level = 0.005 #Step-1 pretest level beta; the bound test runs at alpha - beta (Bonferroni)
        self.step3_nsim = 1000 #Monte Carlo re-randomization draws per candidate na in Step 3 (each draw drives Gurobi solves)
        self.step3_time_limit = None #per-solve time cap (seconds) for each Block-2 bisection step; None = no cap
        self.step3_total_time_limit = None #total time cap (seconds) per Block-2 draw; None = bisect to convergence
        
        self.n_jobs = None #parallel workers for Step 3; None = all cores
        

    def ri_test(self):

        # Uses the observed data in self (y_obs, D, r_obs).
        # Test settings come from the randomization inference attributes set in __init__.
        # The pipeline assumes r1>=r0; the r1<=r0 test runs it with arms swapped
        # (d -> 1-d) and outcomes negated (y -> -y), so y1-y0 keeps its sign.
        if self.y_obs is None or self.r_obs is None or self.D is None:
            raise ValueError('Please set y_obs, D and r_obs first (e.g. via generate_observed_data)')
        
        y, d, r = self.y_obs, self.D, self.r_obs

        def one_test(y, d):

            ########################################################################################
            ####### arm sizes follow d: in the r1<=r0 test (d -> 1-d) the treated arm is the########
            ####### original control arm, and Steps 1-3 read self.n1 / self.n0 #####################
            self.n1 = int(d.sum())
            self.n0 = self.n - self.n1
            self.y_obs, self.D, self.r_obs = y, d, r
            self.y_treat = np.sort(y[(d == 1) & (r == 1)])
            self.y_control = y[(d == 0) & (r == 1)]

            return int(self.randomization_inference_with_attrition_no_covariates())


        if self.direction is None:
            #do two tests, one for each direction; reject only if both reject
            self.Rej = one_test(y, d) * one_test(-y, 1 - d)

        elif self.direction == 'r1>=r0':
            #do test for r1>=r0 direction
            self.Rej = one_test(y, d)
            
        else:
            #do test for r1<=r0 direction
            self.Rej = one_test(-y, 1 - d)

        # restore the original observed data (the r1<=r0 test relabels it)
        self.n1 = int(d.sum())
        self.n0 = self.n - self.n1
        self.y_obs, self.D, self.r_obs = y, d, r
        self.y_treat = np.sort(y[(d == 1) & (r == 1)])
        self.y_control = y[(d == 0) & (r == 1)]
        return self.Rej

    def import_true_data(self, y1,y0,r1,r0,x=None):

        if y1.shape[0]!=self.n or y0.shape[0]!=self.n or r1.shape[0]!=self.n or r0.shape[0]!=self.n:
            raise ValueError('The length of y1, y0, r1 and r0 should be the same as n')

        #import true data
        self.y1 = y1
        self.y0 = y0
        self.r1 = r1
        self.r0 = r0
        self.x = x
        self.ar_ate = np.mean((y1-y0)[np.where((r1==1) & (r0==1))]) #the true ATE for the observed data
        print('The true ATE for the observed data is: ', self.ar_ate)

    def gen_true_table(self, ar_share, ir_share, ate, seed=None):

        ##################################################################
        #####generate the true potential-outcome / reporting table########
        ##################################################################
        # Python port of C_gen_true_table.m: draws standard-normal potential
        # outcomes (the treatment arm shifted by ate) and assigns each unit a
        # reporting type -- always-reporter, if-reporter, or never-reporter --
        # then stores the result in the same attributes import_true_data sets,
        # so the rest of the pipeline is unchanged. Use this in place of
        # import_true_data when running simulations rather than real data.
        #
        # ar_share : share of always-reporters (report under both arms: r1=r0=1)
        # ir_share : share of if-reporters (report under one arm only, per direction)
        # ate      : additive average treatment effect (added to y1)

        if self.direction is None:
            raise ValueError('gen_true_table needs a direction: set direction to "r1>=r0" or "r1<=r0"')
        if seed is not None:
            np.random.seed(seed)

        n_ar = int(round(self.n * ar_share)) #number of always-reporters
        n_ir = int(round(self.n * ir_share)) #number of if-reporters
        n_nr = self.n - n_ar - n_ir          #number of never-reporters
        if n_nr < 0:
            raise ValueError('ar_share + ir_share must not exceed 1')

        #potential outcomes: iid N(0,1), with the treatment arm shifted by ate
        y1 = np.random.normal(0.0, 1.0, self.n) + ate
        y0 = np.random.normal(0.0, 1.0, self.n)

        #reporting status by type, stacked as [always-reporters; never-reporters; if-reporters].
        #if-reporters respond under one arm only, in the maintained monotonicity direction
        #(r1>=r0 -> treatment only; r1<=r0 -> control only).
        ir_r1, ir_r0 = (np.ones(n_ir), np.zeros(n_ir)) if self.direction == 'r1>=r0' \
            else (np.zeros(n_ir), np.ones(n_ir))
        r1 = np.concatenate([np.ones(n_ar), np.zeros(n_nr), ir_r1])
        r0 = np.concatenate([np.ones(n_ar), np.zeros(n_nr), ir_r0])

        #shuffle the reporting rows so reporting type is unrelated to outcome order
        perm = np.random.permutation(self.n)
        r1 = r1[perm]
        r0 = r0[perm]

        #store as the true data (same as import_true_data; no covariates generated)
        self.y1 = y1
        self.y0 = y0
        self.r1 = r1
        self.r0 = r0
        self.x = None
        self.ar_ate = np.mean((y1-y0)[np.where((r1==1) & (r0==1))]) #the true ATE for the observed data
        print('The true ATE for the observed data is: ', self.ar_ate)

    def gen_true_table_ranked(self, ar_share, ir_share, ate, rho=1.0, seed=None):

        ###############################################################################
        ###### boundary-targeting DGP: if-reporter status correlated with outcome ######
        ###############################################################################
        # Companion to gen_true_table. There, reporting type is assigned by an
        # outcome-INDEPENDENT random shuffle (see the `perm` in gen_true_table), so
        # selection is ignorable w.r.t. y: the true always-reporter ATE lands in the
        # INTERIOR (center) of the Lee (2009) identified set and the Imbens-Manski CI
        # massively over-covers -> empirical size ~ 0.
        #
        # Here the if-reporters (the marginal units trimmed by Lee bounds) are instead
        # the EXTREME-outcome units, with strength controlled by rho in [0, 1] via a
        # Gaussian-copula score corr(score, y) = rho:
        #   rho = 0 -> reproduces gen_true_table (interior truth, size ~ 0);
        #   rho = 1 -> if-reporters are exactly the top-outcome units, so the true
        #              always-reporter ATE sits ON the Lee bound (the boundary), where
        #              Imbens-Manski covers at the nominal rate -> size ~ alpha.
        #
        # Potential outcomes are PAIRED (y1 = y0 + ate) so the always-reporter ATE
        # equals `ate` EXACTLY every replication. With ate=0 the true effect is exactly
        # 0, so any Lee CI excluding 0 is a genuine Type-I error (clean size readout).
        if self.direction is None:
            raise ValueError('gen_true_table_ranked needs a direction: set direction to "r1>=r0" or "r1<=r0"')
        if seed is not None:
            np.random.seed(seed)
        if not (0.0 <= rho <= 1.0):
            raise ValueError('rho must be in [0, 1]')

        n_ar = int(round(self.n * ar_share))   # always-reporters (r1=r0=1)
        n_ir = int(round(self.n * ir_share))   # if-reporters (report under one arm)
        n_nr = self.n - n_ar - n_ir            # never-reporters
        if n_nr < 0:
            raise ValueError('ar_share + ir_share must not exceed 1')

        # paired potential outcomes: constant shift => always-reporter ATE == ate exactly
        v = np.random.normal(0.0, 1.0, self.n)
        y0 = v
        y1 = v + ate

        # score correlated rho with the outcome; if-reporters = the most extreme units
        noise = np.random.normal(0.0, 1.0, self.n)
        score = rho * v + np.sqrt(max(0.0, 1.0 - rho ** 2)) * noise
        order = np.argsort(-score)             # highest score (outcome) first
        ir_idx = order[:n_ir]                  # if-reporters: extreme (high) outcomes
        rest = order[n_ir:].copy()
        np.random.shuffle(rest)                # always/never split at random among the rest
        ar_idx = rest[:n_ar]

        r1 = np.zeros(self.n)
        r0 = np.zeros(self.n)
        r1[ar_idx] = 1
        r0[ar_idx] = 1
        # if-reporters respond under one arm only, in the maintained monotonicity direction
        if self.direction == 'r1>=r0':
            r1[ir_idx] = 1
        else:
            r0[ir_idx] = 1
        # never-reporters (the remaining indices) stay 0/0

        self.y1 = y1
        self.y0 = y0
        self.r1 = r1
        self.r0 = r0
        self.x = None
        self.ar_ate = np.mean((y1 - y0)[np.where((r1 == 1) & (r0 == 1))])
        return self.ar_ate

    def generate_assignment_CR(self, seed=None):
        
        ##################################################################
        #####generate randomization with complete randomization (CR)######
        ##################################################################

        if seed is not None:
            np.random.seed(seed)

        #generate randomization
        self.D = np.zeros(self.n)
        self.D[:self.n1] = 1
        np.random.shuffle(self.D) 

    def generate_observed_data(self, seed=None):

        ##################################################################
        #####generate randomization with complete randomization (CR)######
        ##################################################################

        ############################################
        ##check if y1, y0, r1 and r0 are imported###
        ############################################
        if self.y1 is None or self.y0 is None or self.r1 is None or self.r0 is None:
            raise ValueError('Please import y1,y0,r1,r0 data first using import_true_data method')

        self.generate_assignment_CR(seed=seed) #generate random assignments (seed makes it reproducible)
        self.r_obs = self.D*self.r1 + (1-self.D)*self.r0 #observed response indicator
        self.y_obs = np.where(self.r_obs==1, self.D*self.y1 + (1-self.D)*self.y0, np.nan) #observed outcome
        if self.x is not None:
            self.yx_control = np.column_stack((self.y_obs, self.x))[(self.D==0) & (self.r_obs==1)] #observed outcome and covariates for control group
            self.yx_treat = np.column_stack((self.y_obs, self.x))[(self.D==1) & (self.r_obs==1)] #observed outcome and covariates for treated group
        else:
            self.y_control = self.y_obs[ (self.D==0)& (self.r_obs==1)] #observed outcome for control group
            self.y_treat = np.sort(self.y_obs[(self.D==1) & (self.r_obs==1)]) #observed outcome for treated group

    def randomization_inference_with_attrition_no_covariates(self):

        ###################################################
        ######Basic Parameter #############################
        tau = self.tau
        balance_type = self.balance_type
        num_sim_draws = self.num_sim_draws
        seed = self.seed
        sig_level = self.sig_level
        pretest_sig_level = self.pretest_sig_level
        step3_nsim = self.step3_nsim
        step3_time_limit = self.step3_time_limit
        step3_total_time_limit = self.step3_total_time_limit
        n_jobs = self.n_jobs

        ###################################################################
        #####randomization inference with attrition without covariates#####
        ###################################################################
        ############################################
        ##check if observed data is generated#######
        ############################################
        if self.y_obs is None or self.r_obs is None or self.D is None:
            raise ValueError('Please generate observed data first using generate_observed_data method')
        
        self.na1 = int(np.sum(self.r_obs[self.D==1])) #number of possible always reporters in the treated group
        self.na0 = int(np.sum(self.r_obs[self.D==0])) #number of always reporters in the control group
        # Diagnostics surfaced to callers (e.g. python_simulation). Set defaults now so
        # they exist even when Step 3 is skipped (heuristic fail-to-reject returns early).
        self.heuristic_Rej = None
        self.step3_p_value = float('nan')
        self.na_grid = np.arange(self.na1+1) #numbers of possible always reporters in the treated group
        
        #########################################
        ####Safe Guarading ######################
        #########################################
                
        # With no control reporters, zero always-reporters is compatible with
        # the data: every treated reporter may be an if-reporter. Keep that
        # candidate conservatively rather than passing na0=0 to the pretest
        # (which assumes na0>=1) or computing an undefined control mean.
        if self.na0 == 0:
            self.Rej = False
            self.Asy_Rej = False
            self.heuristic_Rej = False
            print('No always-reporters is compatible with the data: no control '
                  'reporters -> fail to reject; skipping Steps 1-3')
            return 0
        # print(self.na_grid)

        ##############################################################
        ###Step 1: pretesting number of always reporters grid#########
        ##############################################################
        
        tol=1e-8
        if (pretest_sig_level < tol):
            print('No pre-testing for the number of always reporters')
        else:
            self.na_grid = Step1_pretest_na_grid_fast(self.na_grid, self.na0, self.n,self.n1, nsim=num_sim_draws, beta=pretest_sig_level, seed=seed)
            print('After pruning, the numbers of possible always reporters in the treated group are: ', self.na_grid)

        ##################################################################################
        ###Step 2: calculate the heuristic lower bound and asymptotic inference###########
        ##################################################################################

        level = sig_level - pretest_sig_level   # Bonferroni-adjusted level for the bound test
        Rej, Asy_Rej, _, obs_L_grid = step2_heuristic_decision_and_asymptotics(
            self.y_treat, self.y_control, self.na0, self.na_grid,
            self.n1, self.n0, balance_type, level)
        self.Rej = Rej
        self.Asy_Rej = Asy_Rej
        self.heuristic_Rej = Rej

        if Rej == 1:
            print('Heuristic randomization test rejects the null hypothesis at significance level %.4f' % (sig_level))
        else:
            print('Heuristic randomization test fails to reject the null hypothesis at significance level %.4f' % (sig_level))

        if Asy_Rej == 1:
            print('Asymptotic-based test rejects the null hypothesis at significance level %.4f' % (sig_level))
        else:
            print('Asymptotic-based test fails to reject the null hypothesis at significance level %.4f' % (sig_level))

        # If the heuristic test fails to reject (Rej == 0), Step 3 cannot change the
        # decision: it only tightens the worst-case quantile *upward*, so its
        # rejection criterion (obs_L > grid_max) is strictly harder than Step 2's.
        # A heuristic non-rejection therefore can never become a rejection -- skip
        # Step 3 and output the non-rejection directly.
        if Rej == 0:
            print('Heuristic test fails to reject; Step 3 cannot reject -> skipping Step 3')
            return Rej

        ##################################################################################
        ###Step 3: Verify Rejection or NonRejection#######################################
        ##################################################################################
        # The heuristic decision is a fast screen; Step 3 tightens the per-na upper
        # bounds (Blocks 1-2) and -- once Block 3 is enabled -- computes the exact
        # upper-bound p-value over the (pretest-pruned) identified set. Step 3 needs,
        # per na, the observed lower bound obs_L from Step 2; only na1 >= 1 values
        # that Step 2 actually evaluated have one. na = na0 + na1 throughout.
        na_grid_step3 = [self.na0 + na1 for na1 in sorted(obs_L_grid)]
        obs_L_by_na = {self.na0 + na1: L for na1, L in obs_L_grid.items()}
        if len(na_grid_step3) == 0:
            raise ValueError('na_grid empty')

        # step3_nsim are the Monte-Carlo re-randomization draws used to build
        # the worst-case quantile -- kept separate (and smaller) from the
        # pretest's num_sim_draws because each draw drives a bounding solve.
        # n_jobs controls Step 3 parallelism (Block 2 bisections + Block 3
        # subproblems run across draws/sub-intervals); default to all cores.
        if n_jobs is None:
            n_jobs = os.cpu_count() or 1
        Step3_Rej, step3_p_value, _ = step3_upper_bound_p_value(
            self.y_treat, self.y_control, self.na0, na_grid_step3,
            self.n1, self.n0, balance_type, level, obs_L_by_na,
            nsim=step3_nsim, seed=seed,
            time_limit=step3_time_limit,
            total_time_limit=step3_total_time_limit,
            n_jobs=n_jobs)
        # Block 3 (exact upper-bound p-value): reject iff the worst-case p-value
        # is at or below the level at every na in the identified set.
        self.Rej = Step3_Rej
        self.step3_p_value = step3_p_value
        if Step3_Rej:
            print('Step 3: rejects the null hypothesis at significance level %.4f (worst-case p-value=%.4f)'
                  % (sig_level, step3_p_value))
        else:
            print('Step 3: fails to reject the null hypothesis at significance level %.4f (worst-case p-value=%.4f)'
                  % (sig_level, step3_p_value))

        return self.Rej
