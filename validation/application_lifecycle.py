"""Registered application contract checks, using the isolated acceptance fixture."""
import copy
import csv
import math
import time


def run(request, data, root, restart, audit_trials, search):
    def call(path, body=None, status=200, method=None):
        actual, result = request(path, body, method=method)
        assert actual == status, (path, actual, result)
        return result

    def wait(ack):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if not any(n['netID'] == ack['netID'] for n in call('networks')):
                return
            time.sleep(.05)
        raise TimeoutError(ack)

    snapshots = {}
    for task, width in [('regression', 2), ('binary', 1), ('multiclass', 3)]:
        name = 'application_' + task
        path = 'models/' + name
        categorical = task != 'regression'
        classes = 3 if task == 'multiclass' else 2
        targets = ['target'] if categorical else ['a', 'b']
        tolerances = [] if categorical else [0.0, 0.25]
        populations = {}
        for population, count, offset in [('training', 24, 0), ('validation', 7, 24), ('testing', 11, 31)]:
            filename = name + '-' + population + '.csv'
            populations[population] = '/' + filename
            with (data / filename).open('w') as stream:
                writer = csv.writer(stream)
                for i in range(offset, offset + count):
                    y = [i % classes] if categorical else [10 + i/50, 20 + i/25]
                    writer.writerow(y + [i/50, (i % 5)/5])
        problem = dict(task=task, datasets=populations,
                       schema=dict(inputNames=['x', 'z'], targetNames=targets,
                                   classNames=[str(i) for i in range(classes)] if categorical else [],
                                   targetPosition='first', hasHeader=False),
                       success=dict(minimumCorrectPercentage=100, absoluteOutputTolerances=tolerances),
                       budget=dict(maximumCandidates=4, maximumConcurrentCandidates=1,
                                   maximumElapsedSeconds=120, maximumServerSeconds=120))
        bad = copy.deepcopy(problem)
        bad['datasets']['testing'] = bad['datasets']['training']
        call(path+'/problem', bad, 400, 'PUT')
        call(path+'/problem', problem, 201, 'PUT')
        call(path+'/problem', problem, 200, 'PUT')
        call(path+'/test', {}, 409)
        bad = copy.deepcopy(problem)
        bad['success']['minimumCorrectPercentage'] = 99
        call(path+'/problem', bad, 409, 'PUT')
        call(path+'/train', {'outputTolerances': [1]}, 400)
        call(path+'/train', {'autoSearch': True, 'maxTrials': 5}, 400)
        if task == 'regression':
            anchor, records = search(name, dict(autoSearch=True, maxTrials=4, maxEpochs=2))
            entry = call(path)
            audit_trials(anchor, records, False, populations['validation'],
                         data/'models'/(name+'.mtx'), entry, True)
        else:
            wait(call(path+'/train', dict(neurons=[2,4,width], maxEpochs=2, timeout=30)))
        assert call(path)['trained'], name
        matrix = data/'models'/(name+'.mtx')
        def snapshot():
            return matrix.read_bytes(), call(path), (root/'models.json').read_bytes()
        before = snapshot()
        rows = [[i/50, (i%5)/5] for i in range(31,42)]
        prediction = call(path+'/predict', {'rows': rows})['predictions']
        assert len(prediction) == len(rows)
        evaluation = call(path+'/test', {})
        assert evaluation['task'] == task and evaluation['population'] == 'testing'
        assert evaluation['rows'] == 11 and evaluation['minimumCorrectPercentage'] == 100
        assert evaluation['passed'] == (evaluation['percentFactsCorrect'] >= 100)
        assert math.isfinite(evaluation['meanObjectiveLoss'])
        if categorical:
            assert 'absoluteOutputTolerances' not in evaluation
            assert all(type(p['class']) is int and 0 <= p['class'] < classes for p in prediction)
        else:
            assert evaluation['absoluteOutputTolerances'] == tolerances
            assert all(len(p['values']) == 2 and all(map(math.isfinite, p['values'])) for p in prediction)
            assert all(math.isfinite(evaluation[k]) for k in ('mae', 'rmse'))
        call(path+'/test', {'infile': populations['training']}, 400)
        assert snapshot() == before, ('test changed published state', name)
        call(path+'/train', {'continueTraining': True, 'outputTolerances': [1]}, 400)
        wait(call(path+'/train', {'continueTraining': True, 'maxEpochs': 4, 'timeout': 30}))
        assert call(path)['problem'] == problem
        assert matrix.read_bytes() != before[0], ('continuation did not publish', name)
        before = snapshot()
        training = data/populations['training'].lstrip('/')
        original = training.read_bytes()
        try:
            training.unlink()
            call(path+'/train', dict(neurons=[2,4,width], maxEpochs=2), 400)
            assert snapshot() == before, ('failed training changed published state', name)
        finally:
            training.write_bytes(original)
        snapshots[name] = (matrix.read_bytes(), call(path), rows,
                           call(path+'/predict', {'rows': rows}), call(path+'/test', {}))
    restart()
    for name, (matrix, entry, rows, prediction, evaluation) in snapshots.items():
        path = 'models/'+name
        assert call(path) == entry
        assert (data/'models'/(name+'.mtx')).read_bytes() == matrix
        assert call(path+'/predict', {'rows': rows}) == prediction
        actual = call(path+'/test', {})
        for key, value in evaluation.items():
            if isinstance(value, float):
                assert math.isclose(actual[key], value, rel_tol=1e-5, abs_tol=1e-6), (key, actual, evaluation)
            else:
                assert actual[key] == value, (key, actual, evaluation)
    print('Registered application lifecycle passed', flush=True)
