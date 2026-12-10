# NNSD — Architecture Specification

**Status:** Draft for review
**Version:** 0.1
**Scope:** NNSD computational engine, nnsd_client coordinator, and distributed modeling infrastructure

## 1. Mission

NNSD is a distributed modeling system whose objective is to discover the best practical approximation of an unknown function for a given business problem, within reasonable computational and economic constraints.

The user should understand the business problem, the data available to describe it, and what constitutes an acceptable result. The user should not be required to understand neural network architecture, input transformations, optimization algorithms, hyperparameter selection, or computational resource allocation.

The system is intended to deliver professional modeling capabilities using inexpensive, heterogeneous, consumer-grade computational equipment. It does not require specialized AI factories, high-bandwidth accelerator interconnects, or large language models (LLMs).

## 2. Scope and design philosophy

The initial scope is supervised classification and regression over structured numerical inputs, including binary classification, mutually exclusive multiclass classification, and single- or multi-output regression.

NNSD is not intended to train foundation models or solve every possible machine learning problem. Its economic proposition is that a substantial population of real-world business problems can be addressed using relatively small function approximators and intelligent coordination of commodity computational resources. The breadth of that population is an empirical question to be evaluated, not an assumed result.

The following principles govern the architecture:

- Mathematical correctness precedes performance optimization.
- The user specifies the problem, not the neural network.
- The representation of the input domain is part of the modeling problem.
- Model discovery is a bounded optimization problem, not an exhaustive search.
- Computational resources are heterogeneous, shared, and replaceable.
- Use the least expensive computational mechanism capable of performing a task correctly.
- Use deterministic algorithms and numerical methods where they suffice. An LLM may interpret results or communicate with users, but must not be required for model discovery, training, selection, scheduling, or inference.
- Source code should remain readable, efficient, and suitable for teaching. Mathematical operations and engineering decisions should be explicit rather than obscured by unnecessary abstractions.
- Incorrect or obsolete implementations should be replaced rather than preserved solely for backward compatibility.

## 3. System responsibilities

The system consists of three principal layers.

```text
Business applications
        |
        v
nnsd_client: problem analysis, model discovery, coordination,
             evaluation, persistence and inference services
        |
        v
NNSD computational engines: CPU/GPU training, testing and inference
        |
        v
Local execution storage and shared persistent storage
```

### 3.1 NNSD computational engine

NNSD executes explicitly specified neural networks. It is responsible for network initialization, input and regression-output standardization, forward propagation, objective evaluation, backpropagation, optimization, training termination, testing, inference, and network persistence.

It provides mathematically consistent CPU and GPU implementations. Numerical equivalence is assessed within appropriate floating-point tolerances rather than requiring bitwise equality between computational backends.

Training success must be verified using fixed weights. Classification correctness and confidence are distinct measurements. Regression correctness is evaluated against specified tolerances independently of the differentiable training objective.

NNSD reports execution status, resource capabilities, and measured results to the coordinator. It does not determine which architecture or input representation best addresses a business problem.

### 3.2 nnsd_client coordinator

The coordinator owns the complete modeling job. It analyzes the supplied problem, generates candidate function approximators, places their execution on suitable servers, monitors progress, evaluates competing models, allocates further computational resources, selects a winner, and returns a deployable model.

It is also responsible for cancellation, recovery, artifact ownership, and cleanup. Its business-facing interface must remain independent of the physical computational infrastructure.

### 3.3 Distributed infrastructure

Computational engines may differ in CPU architecture, core count, system memory, GPU capabilities, GPU memory, execution throughput, and availability. The infrastructure must support incremental expansion and replacement without requiring a homogeneous cluster.

The initial implementation may use statically configured servers and local or shared filesystem storage. Dynamic discovery, empirical resource characterization, and object storage integration follow the completion of the core coordination capability.

## 4. Business problem submission contract

A modeling job describes a business problem rather than a particular neural network.

The submitting application supplies:

| Information | Purpose |
|---|---|
| Training population | Observations used to fit transformations and learn weights |
| Validation population | Observations used to compare candidate models |
| Testing population | Independent final assessment of the selected model |
| Input schema | Feature definitions, ordering, and data format |
| Output schema and task type | Target definitions and classification or regression semantics |
| Success criteria | Required correctness, acceptable prediction error, or other business-relevant evaluation criteria |
| Computational constraints | Time, resource, or economic budget; defaults may be provided by the service |

The coordinator validates the supplied data and checks that the schemas and task definitions are consistent. It must not silently infer business semantics from numeric representations; integer targets, for example, do not necessarily imply classification.

The user remains responsible for the representativeness of the populations, the appropriateness of their separation, and the economic meaning of the success criteria. The system should identify detectable data defects and leakage risks but cannot guarantee that the supplied data correctly represents the business problem.

Architecture, optimizer, learning rate, hidden activation, preprocessing, regularization, and server selection are normally coordinator decisions. Explicit low-level execution interfaces may remain available for research, teaching, and controlled experiments.

## 5. Model discovery as bounded function approximation

A candidate model is a composition:

    f_hat(x) = N_theta(T_phi(x))

where T_phi is a fitted input transformation and N_theta is a neural network with a particular architecture and learned parameters. NNSD's internal standardization and output transformation are included in the effective network function.

The coordinator searches a finite population of candidates under a computational budget B. It seeks the best observed validation performance subject to the business requirements and practical execution constraints. It does not claim to find a global optimum over all possible functions.

The search includes three dimensions:

1. Input representation: original features, PCA, and potentially other justified transformations.
2. Network architecture: hidden layer count and width, subject to task and resource constraints.
3. Training hyperparameters: optimizer, learning rate, regularization, and other supported training parameters.

The search policy must be bounded by explicit limits on candidate count, concurrency, execution time, and aggregate resource consumption. The initial policy should use understandable heuristics and competitive evaluation rather than exhaustive Cartesian-product search.

The system should eventually account for diminishing marginal returns: additional exploration is justified only when its expected improvement warrants its computational cost. The exact stopping and economic scoring policies remain to be established empirically.

## 6. Dataset characterization and input transformations

Dataset analysis is performed once per modeling job and shared across candidate generation. Relevant characteristics include input and output dimensions, population size, feature distributions, constant dimensions, correlations, class distributions, invalid observations, and potential redundancy.

The coordinator uses these characteristics to propose reasonable architectures and input representations. It must not treat unsupervised measures of input variance as proof of predictive importance.

The identity transformation is the baseline. PCA is the first additional transformation to be investigated. Both full-dimensional and reduced-dimensional PCA may be useful experimental candidates: full-dimensional PCA changes the numerical representation without fundamentally increasing the expressive power of a fully connected network, while dimensionality reduction may improve generalization or discard useful predictive information.

All fitted transformations are learned exclusively from the training population. The same fitted parameters are applied to validation, testing, and subsequent inference. Candidates sharing a transformation should reuse the transformed datasets rather than repeat the computation.

The coordinator owns external input transformations. NNSD receives the resulting numerical inputs and performs its own established normalization. The transformation order and all fitted parameters must be recorded so inference reproduces training-time semantics.

The first executable coordinator milestone uses the identity transformation. PCA follows after the complete candidate lifecycle has been validated.

## 7. Candidate generation and competitive training

The coordinator generates a small population of plausible candidates using explicit heuristics derived from the problem characteristics. Candidate generation must be independently testable and should record the rationale for each proposed configuration.

Each candidate has a unique identity within its modeling job, its own execution state and artifacts, and a recorded architecture, transformation, hyperparameters, and initialization information.

The coordinator dispatches candidates to available computational engines and monitors their progress. It may allow candidates to complete, terminate unpromising candidates early, or allocate additional resources to promising candidates.

A staged competitive search, such as successive halving, is a reasonable initial policy. It is not a mandatory permanent algorithm. Early decisions should account for the fact that learning curves can cross and that an initially slower-learning network may ultimately generalize better.

Candidate comparisons should use fixed-weight validation results on the same validation population. Online training statistics are useful diagnostics but are not substitutes for validation measurements. Failed validation must not cause training performance to be substituted for validation performance.

The coordinator should preserve the actual selected trained instance rather than automatically discard its learned weights and start over. Continuing an interrupted run requires explicit checkpoint semantics. If optimizer state is not persisted, resumed optimization must not be described as mathematically equivalent to uninterrupted training.

## 8. Evaluation, selection and finalization

The following quantities serve different purposes and must remain distinct:

| Quantity | Purpose |
|---|---|
| Training objective loss | Measure progress of numerical optimization |
| Validation performance | Compare generalization of competing candidates |
| Percentage of correct facts | Measure satisfaction of defined correctness criteria |
| Classification confidence | Describe prediction certainty; not correctness or calibrated reliability by itself |
| Independent test performance | Assess the final selected model |
| Computational cost | Measure resources consumed in discovery and deployment |

Regression evaluation should report meaningful errors in original output units as well as normalized objective measurements. For multiple outputs, the evaluation policy must specify how output errors contribute to business success. Classification evaluation should account for class imbalance when appropriate.

The selection policy must be explicit and consistent across candidates. A reasonable starting policy is to prioritize satisfaction of business requirements, then validation performance and practical execution cost. The exact ranking and trade-offs are subject to review; no universal metric is assumed to represent every business problem.

The independent test population must not influence candidate selection, hyperparameter adjustment, or transformation fitting. Once the winner is selected and finalized, it is evaluated on that population. If no candidate meets the requirements, the system reports that outcome and may return the best observed candidate clearly identified as not meeting the target.

## 9. Model persistence and inference

A deployable model is more than a network matrix. It comprises the complete function approximation pipeline:

- Original input and output schemas and task semantics.
- Fitted input transformation, including identity where applicable.
- Network matrix, including learned weights and normalization parameters.
- Architecture and training configuration.
- Evaluation results, provenance, and computational cost.
- Version information and identifiers for the datasets and software used.

The coordinator must apply the selected transformation consistently during inference and return predictions in the original business domain. Applications should not need to know which input transformation or physical server was selected.

The selected model must be persisted and verified before intermediate artifacts are removed. Reproducibility requires recording random seeds or initialization state, dataset identities, execution configuration, and software versions where available. Exact reproduction across different hardware is not assumed.

## 10. Job lifecycle and artifact ownership

A modeling job progresses through submission, validation, analysis, candidate generation, execution, selection, final evaluation, persistence, and cleanup. Failure and cancellation are explicit terminal outcomes.

The coordinator owns all candidate artifacts. Each candidate's files must be distinguishable from those of other candidates and jobs. Shared source datasets and transformed datasets must not be deleted while still referenced by another execution or retained model.

When a candidate is eliminated, the coordinator cancels active execution if necessary, confirms that the execution has terminated, and removes its temporary matrices, checkpoints, outputs, failed-fact files, and detailed statistics. A compact summary of the candidate configuration, measured performance, resource consumption, and reason for elimination may be retained for audit and improvement of search heuristics.

The system must not delete artifacts belonging to the selected model or another job. Cleanup operations should be idempotent. Distributed recovery must reconcile interrupted jobs and orphaned artifacts after coordinator or server failures.

The first implementation may use simpler local state and cleanup mechanisms, but the ownership model must accommodate durable distributed recovery.

## 11. Resource discovery and scheduling

The coordinator evaluates the available computational engines before placing new executions. It selects the least-loaded suitable resource, accounting for differences in hardware capability and expected execution performance rather than treating all servers as interchangeable.

A resource description should include server identity, availability, CPU capacity, system memory, GPU devices and memory, supported execution backends, current utilization, active jobs, and committed resources. Resource measurements must have timestamps so stale information can be recognized.

Scheduling initially uses statically configured servers and simple load-based placement. It must reserve capacity for dispatched jobs to avoid oversubscription while utilization measurements catch up.

Dynamic discovery and resource evaluation are the third major development milestone. The eventual scheduler should use measured performance profiles, memory feasibility, expected completion time, and resource cost. Benchmarking should characterize representative network sizes and workloads rather than rely exclusively on advertised peak FLOPS.

Multiple business modeling jobs should be able to share the cluster. Scheduling must eventually account for fairness, resource limits, failures, and tenant isolation. These policies require further specification.

The target architecture distributes independent candidate executions across servers. Distributed gradient computation within a single network is not a requirement of the initial system.

## 12. Shared storage and execution locality

Persistent storage should be accessible to the coordinator and computational engines. An S3-compatible object store such as RustFS is a candidate implementation, not a required dependency.

Shared storage holds original datasets, reusable transformed datasets, persistent checkpoints, selected models, and job metadata. Active execution files and scratch data should be staged locally. Where practical, training datasets should remain resident in accelerator memory during training.

Object storage must not be assumed to provide POSIX filesystem semantics. The storage integration must define staging, integrity verification, publication, and deletion explicitly. The coordinator should depend on a storage abstraction rather than a particular vendor or deployment.

## 13. Commodity infrastructure and economics

The reference design target is approximately 100 heterogeneous consumer-grade computational engines, each with approximately 32 GB of system memory and a consumer GPU with 8–16 GB of memory. Different GPU generations and performance characteristics are expected.

At an illustrative acquisition cost of $1,000 per computational engine, the hardware population costs approximately $100,000, excluding shared storage, networking, facility construction, power distribution, cooling, maintenance, and administration. This is a design hypothesis, not a validated facility quotation.

The facility concept is a low-cost warehouse with commodity networking and air-cooled computational equipment. Specialized accelerator interconnects and direct liquid cooling of individual servers are not assumed necessary.

Centralized DC power distribution with local DC converters is an option to investigate if it reduces total installed and operating costs compared with individual consumer power supplies. Air-to-water heat exchange and buried heat rejection loops are also options to investigate. Their feasibility depends on electrical safety, redundancy, conversion efficiency, local climate, soil thermal properties, sustained heat load, and installation cost. These are facility engineering hypotheses, not software requirements or approved engineering designs.

The system should be evaluated by useful modeling output rather than infrastructure prestige or theoretical peak compute. Relevant economic measurements include cost per successful model, time to acceptable model, candidate evaluations per hour, energy per modeling job, concurrent job capacity, and inference cost.

## 14. Logical coordinator responsibilities

The following are logical responsibilities, not a mandate to create a separate class for each one.

| Responsibility | Function |
|---|---|
| Business API | Accept problems and expose job and model results |
| Job controller | Own lifecycle, state transitions, budgets, and cancellation |
| Dataset analyzer | Validate and characterize populations |
| Input transformer | Fit, apply, cache, and persist transformations |
| Candidate generator | Propose architectures and training configurations |
| Search controller | Monitor, compare, eliminate, and promote candidates |
| Model evaluator | Apply consistent validation and final testing policies |
| Resource registry and scheduler | Characterize resources and place executions |
| Execution client | Communicate with NNSD computational engines |
| Model manager and inference pipeline | Persist complete models, apply transformations, and manage artifacts |
| State and storage services | Support recovery, shared data, and durable ownership |

The existing coordinator source must be assessed against these responsibilities before deciding which components to retain, modify, replace, or remove. This specification does not presume that the current class structure is correct or incorrect.

## 15. Development milestones

### Milestone 1 — Correct computational engine

Establish mathematically correct CPU and GPU execution, task-specific output mathematics, numerical validation, persistence, and reliable termination. Much of this work has been completed; remaining real-world validation and performance work must be tracked explicitly.

### Milestone 2 — Intelligent coordination

| Increment | Deliverable |
|---|---|
| 2.0 | Review this specification and perform a source gap analysis |
| 2.1 | Business problem contract and job lifecycle |
| 2.2 | Dataset characterization and candidate generation |
| 2.3 | Candidate execution, monitoring, validation, and competitive elimination using statically configured servers |
| 2.4 | Winner completion, independent testing, persistence, inference, and cleanup |
| 2.5 | PCA and competition between input representations |
| 2.6 | End-to-end real-world validation |

The first complete vertical slice should operate on the existing development machine without requiring dynamic discovery or object storage. It should demonstrate the entire modeling lifecycle before expanding the search space.

### Milestone 3 — Heterogeneous distributed infrastructure

Implement dynamic server discovery, resource characterization, performance-aware scheduling, shared storage, failure recovery, and scalability validation. Test coordination with simulated resources before requiring a large physical cluster. The design target is approximately 100 heterogeneous engines.

### Subsequent economic validation

Measure the relationship between modeling quality, computational investment, elapsed time, energy consumption, and hardware cost. Determine empirically which classes of business problems the system can address economically.

## 16. Acceptance criteria

The coordinator milestone is successful when a user can submit a properly defined modeling problem without specifying a neural network architecture and receive a complete, usable model or an explicit report that the success criteria could not be achieved within the budget.

The initial real-world validation population consists of MNIST (multiclass classification), Tox21 (binary classification), California Housing (regression), and Superconductivity (regression). Multi-output regression must also have dedicated correctness and integration tests.

For each problem, record the candidate population, selected configuration, validation and independent test results, resource consumption, elapsed time, and comparison with manually designed reference networks where available. Verify inference from the persisted model and confirm that eliminated candidate artifacts have been cleaned up.

Additional tests must cover invalid data, unavailable servers, failed validation, cancellation, exhausted budgets, artifact ownership, and recovery. Scheduler tests should cover heterogeneous capabilities, stale measurements, and concurrent dispatch.

## 17. Open engineering decisions

The following matters require explicit design or empirical evaluation before implementation is finalized:

- Business-facing evaluation and ranking policies, including multi-output tolerances and imbalanced classification.
- Initial candidate-generation heuristics and competitive search budgets.
- Fixed-weight validation of active candidates, checkpoint consistency, and optimizer-state persistence.
- Resource accounting, concurrency limits, fairness, and recovery semantics.
- Transformation implementation, serialization, and inference integration.
- Durable model publication and shared artifact reference management.
- Dynamic discovery protocol, resource reservation, and storage integration.
- Facility power, cooling, and total cost of ownership.

These open decisions should not prevent implementation of the first complete coordinator lifecycle. They should be resolved in the appropriate milestone rather than hidden in incidental implementation choices.

## 18. Architectural authority

This document establishes the intended system and its governing principles. Detailed protocols, data structures, algorithms, and test plans should follow from it. Changes to the architecture should be deliberate and documented.

The immediate engineering activity following review of this specification is a gap analysis of the existing nnsd_client implementation. Further coordinator modifications should be justified by the responsibilities and milestones defined here.
