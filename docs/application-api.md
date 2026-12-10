# Registered application API (0012c3)

Use the client HTTP service, not the engine. Dataset paths refer to files already
staged under the tenant's shared mount. CSV targets are numeric, with zero-based
integer labels for classification. The schema describes column order, not a
name-based CSV mapping. Use distinct, immutable population files. Registration
compares JSON definitions; use a new name to change the business problem.

Example (two-output regression, Python standard library):

```python
import json, urllib.request
base = 'http://localhost:8080/api/models/investment'
def api(suffix='', body=None, method=None):
    req = urllib.request.Request(base + suffix, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=75) as response:
        return json.load(response)
problem = {
    'task': 'regression',
    'datasets': {'training': '/train.csv', 'validation': '/validation.csv',
                 'testing': '/test.csv'},
    'schema': {'inputNames': ['feature1', 'feature2'],
               'targetNames': ['return', 'risk'], 'targetPosition': 'first'},
    'success': {'minimumCorrectPercentage': 80,
                'absoluteOutputTolerances': [0.02, 0.01]},
    'budget': {'maximumCandidates': 4, 'maximumConcurrentCandidates': 1,
               'maximumElapsedSeconds': 600, 'maximumServerSeconds': 600}}
api('/problem', problem, 'PUT')
ack = api('/train', {'autoSearch': True, 'maxEpochs': 100})
# Training is asynchronous. Wait for completion before using the model.
# On a fresh name, GET can report trained=true after publication. On an
# existing name that flag alone cannot establish that a new job succeeded.
# The existing administrative WebSocket /ws/{netID} and history provide
# operation diagnostics; there is no durable named-operation status endpoint.
# After confirmed completion:
# evaluation = api('/test', {})
# predictions = api('/predict', {'rows': [[0.1, 0.2], [0.3, 0.4]]})
# api('/train', {'continueTraining': True, 'maxEpochs': 200, 'timeout': 60})
```

Use the configured client port and add `Authorization: Bearer <api-key>` when
 tenants are configured. Binary uses one target and two classNames; multiclass
 uses one target and at least three classNames. Omit regression tolerances for
 classification. Prediction returns integer `class`, scalar `value`, or vector
 `values` in input row order. Test returns percentage (0–100), not a fraction.
 A failed business threshold is a normal HTTP 200 with `passed: false`.

## Remaining limitations (source review)

- The admission mutex serializes named requests, including synchronous waits.
  Search candidates are sequential per search, not globally across models.
- Training and search acknowledge dispatch, not publication. The named API lacks
  a durable operation identifier/status abstraction independent of engine IDs.
- Search budgets are dispatch limits; training checks timeout cooperatively and
  TEST has no hard deadline. Client wall-clock accounting includes transport.
- Matrix promotion and registry replacement are separate renames, not a durable
  transaction. Registry save logs failures without propagating them. A crash
  between renames can leave mismatched metadata and matrix. No fsync guarantee.
- Restart loads registry entries, not active search sessions or in-flight jobs.
  Timed-out testing may leave private files; inference timeout does not establish
  that the engine stopped. Avoid restarting during operations.
- Population independence is path-based, not content-based; callers must keep
  datasets immutable and prevent aliases or leakage. Continuation relies on the
  engine's persisted training-population checks.
- Legacy unregistered named training remains available; this document covers
  registered application use. Do not mix low-level operations with named models.
- Testing requires the registering tenant, even for administrators. History and
  prediction permit administrator access. Delete is administrator-only.
