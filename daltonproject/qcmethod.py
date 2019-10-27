class QCMethod:
    """Specify the QC method including all associated settings."""
    def __init__(self, qc_method):
        self.qc_method_settings = {}
        self.qc_method(qc_method=qc_method)

    def qc_method(self, qc_method):
        if not isinstance(qc_method, str):
            raise TypeError('QC method must be given as a string')
        self.qc_method_settings.update({'qc_method': qc_method.upper()})

    def scf_threshold(self, threshold):
        if not isinstance(threshold, float):
            raise TypeError('SCF threshold must be given as a float')
        self.qc_method_settings.update({'scf_threshold': threshold})
