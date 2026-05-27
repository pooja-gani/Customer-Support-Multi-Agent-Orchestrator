"""
Evaluation schemas for structured outputs
"""

from typing import List, Dict, Any, Optional, Union
from datetime import datetime
from enum import Enum
from pydantic import Field, BaseModel, validator


class TestScenario(BaseModel):
    """Test scenario schema"""
    
    scenario_id: str = Field(..., description="Scenario ID")
    name: str = Field(..., description="Scenario name")
    description: str = Field(..., description="Scenario description")
    
    category: str = Field(..., description="Scenario category")
    difficulty: str = Field("medium", description="Difficulty level")
    
    user_input: str = Field(..., description="User input text")
    user_id: str = Field("test_user_001", description="Test user ID")
    
    expected_intents: List[str] = Field(default_factory=list, description="Expected intents")
    expected_agent_types: List[str] = Field(default_factory=list, description="Expected agent types")
    
    expected_outcomes: List[str] = Field(default_factory=list, description="Expected outcomes")
    expected_tools: List[str] = Field(default_factory=list, description="Expected tools to be called")
    
    should_escalate: Optional[bool] = Field(default=None, description="Whether escalation is expected (None = don't care)")
    should_parallel: Optional[bool] = Field(default=None, description="Whether parallel execution is expected (None = don't care)")
    
    test_data: Dict[str, Any] = Field(default_factory=dict, description="Additional test data")
    tags: List[str] = Field(default_factory=list, description="Tags")
    
    @validator('category')
    def validate_category(cls, v):
        valid_categories = ['billing', 'tech_support', 'account', 'multi_intent', 'safety', 'escalation', 'performance']
        if v not in valid_categories:
            raise ValueError(f'Category must be one of {valid_categories}')
        return v
    
    @validator('difficulty')
    def validate_difficulty(cls, v):
        valid_difficulties = ['easy', 'medium', 'hard', 'expert']
        if v not in valid_difficulties:
            raise ValueError(f'Difficulty must be one of {valid_difficulties}')
        return v


class EvaluationMetrics(BaseModel):
    """Evaluation metrics schema"""
    
    total_scenarios: int = Field(..., description="Total number of scenarios")
    passed_scenarios: int = Field(..., description="Number of passed scenarios")
    failed_scenarios: int = Field(..., description="Number of failed scenarios")
    
    success_rate: float = Field(..., ge=0.0, le=1.0, description="Overall success rate")
    
    routing_accuracy: float = Field(..., ge=0.0, le=1.0, description="Intent routing accuracy")
    agent_accuracy: float = Field(..., ge=0.0, le=1.0, description="Agent selection accuracy")
    
    avg_response_time: float = Field(..., description="Average response time in seconds")
    avg_confidence: float = Field(..., ge=0.0, le=1.0, description="Average confidence score")
    
    escalation_rate: float = Field(..., ge=0.0, le=1.0, description="Escalation rate")
    parallel_execution_rate: float = Field(..., ge=0.0, le=1.0, description="Parallel execution rate")
    
    tool_success_rate: float = Field(..., ge=0.0, le=1.0, description="Tool execution success rate")
    reviewer_approval_rate: float = Field(..., ge=0.0, le=1.0, description="Reviewer approval rate")
    
    safety_violations: int = Field(0, description="Number of safety violations")
    pii_incidents: int = Field(0, description="Number of PII incidents")
    
    cost_per_interaction: float = Field(..., description="Average cost per interaction")
    token_usage_per_interaction: int = Field(..., description="Average token usage per interaction")
    
    @validator('success_rate')
    def validate_success_rate(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Success rate must be between 0.0 and 1.0')
        return v
    
    @validator('routing_accuracy')
    def validate_routing_accuracy(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Routing accuracy must be between 0.0 and 1.0')
        return v
    
    @validator('agent_accuracy')
    def validate_agent_accuracy(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Agent accuracy must be between 0.0 and 1.0')
        return v
    
    @validator('avg_confidence')
    def validate_avg_confidence(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Average confidence must be between 0.0 and 1.0')
        return v


class ScenarioResult(BaseModel):
    """Individual scenario result schema"""
    
    scenario_id: str = Field(..., description="Scenario ID")
    passed: bool = Field(..., description="Whether scenario passed")
    
    execution_time: float = Field(..., description="Execution time in seconds")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    
    detected_intents: List[str] = Field(default_factory=list, description="Detected intents")
    selected_agents: List[str] = Field(default_factory=list, description="Selected agents")
    
    tools_called: List[str] = Field(default_factory=list, description="Tools actually called")
    outcomes: List[str] = Field(default_factory=list, description="Actual outcomes")
    
    escalated: bool = Field(default=False, description="Whether escalation occurred")
    parallel_executed: bool = Field(default=False, description="Whether parallel execution occurred")
    
    errors: List[str] = Field(default_factory=list, description="Errors encountered")
    warnings: List[str] = Field(default_factory=list, description="Warnings generated")
    
    actual_response: Optional[str] = Field(None, description="Actual response content")
    expected_response: Optional[str] = Field(None, description="Expected response content")
    
    similarity_score: Optional[float] = Field(None, description="Response similarity score")
    
    cost_breakdown: Dict[str, float] = Field(default_factory=dict, description="Cost breakdown")
    token_usage: Dict[str, int] = Field(default_factory=dict, description="Token usage")
    
    @validator('confidence_score')
    def validate_confidence_score(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Confidence score must be between 0.0 and 1.0')
        return v
    
    @validator('similarity_score')
    def validate_similarity_score(cls, v):
        if v is not None and not 0.0 <= v <= 1.0:
            raise ValueError('Similarity score must be between 0.0 and 1.0')
        return v


class EvaluationResult(BaseModel):
    """Complete evaluation result schema"""
    
    evaluation_id: str = Field(..., description="Evaluation ID")
    timestamp: datetime = Field(default_factory=datetime.now, description="Evaluation timestamp")
    
    total_scenarios: int = Field(..., description="Total scenarios evaluated")
    passed_scenarios: int = Field(..., description="Number of passed scenarios")
    failed_scenarios: int = Field(..., description="Number of failed scenarios")
    
    overall_metrics: EvaluationMetrics = Field(..., description="Overall metrics")
    scenario_results: List[ScenarioResult] = Field(default_factory=list, description="Individual scenario results")
    
    category_breakdown: Dict[str, Dict[str, Any]] = Field(default_factory=dict, description="Performance by category")
    difficulty_breakdown: Dict[str, Dict[str, Any]] = Field(default_factory=dict, description="Performance by difficulty")
    
    performance_trends: Dict[str, List[float]] = Field(default_factory=dict, description="Performance trends")
    
    recommendations: List[str] = Field(default_factory=list, description="Recommendations for improvement")
    critical_issues: List[str] = Field(default_factory=list, description="Critical issues found")
    
    cost_analysis: Dict[str, Any] = Field(default_factory=dict, description="Cost analysis")
    performance_analysis: Dict[str, Any] = Field(default_factory=dict, description="Performance analysis")
    
    summary_report: str = Field(..., description="Summary report")
    detailed_report: Optional[str] = Field(None, description="Detailed report")
    
    evaluation_duration: float = Field(..., description="Total evaluation duration in seconds")
    
    @validator('evaluation_duration')
    def validate_evaluation_duration(cls, v):
        if v < 0:
            raise ValueError('Evaluation duration must be non-negative')
        return v


class BenchmarkConfig(BaseModel):
    """Benchmark configuration schema"""
    
    benchmark_id: str = Field(..., description="Benchmark ID")
    name: str = Field(..., description="Benchmark name")
    description: str = Field(..., description="Benchmark description")
    
    scenarios: List[TestScenario] = Field(..., description="Test scenarios")
    parallel_execution: bool = Field(default=True, description="Enable parallel execution")
    
    max_concurrent_scenarios: int = Field(5, description="Maximum concurrent scenarios")
    timeout_per_scenario: int = Field(300, description="Timeout per scenario in seconds")
    
    enable_cost_tracking: bool = Field(default=True, description="Enable cost tracking")
    enable_performance_tracking: bool = Field(default=True, description="Enable performance tracking")
    
    output_format: str = Field("json", description="Output format")
    save_detailed_logs: bool = Field(default=True, description="Save detailed logs")
    
    @validator('output_format')
    def validate_output_format(cls, v):
        valid_formats = ['json', 'csv', 'xml', 'yaml']
        if v not in valid_formats:
            raise ValueError(f'Output format must be one of {valid_formats}')
        return v


class PerformanceReport(BaseModel):
    """Performance report schema"""
    
    report_id: str = Field(..., description="Report ID")
    timestamp: datetime = Field(default_factory=datetime.now, description="Report timestamp")
    
    agent_performance: Dict[str, Dict[str, float]] = Field(default_factory=dict, description="Agent performance metrics")
    tool_performance: Dict[str, Dict[str, float]] = Field(default_factory=dict, description="Tool performance metrics")
    
    latency_analysis: Dict[str, float] = Field(default_factory=dict, description="Latency analysis")
    throughput_analysis: Dict[str, float] = Field(default_factory=dict, description="Throughput analysis")
    
    error_analysis: Dict[str, Any] = Field(default_factory=dict, description="Error analysis")
    bottleneck_analysis: Dict[str, Any] = Field(default_factory=dict, description="Bottleneck analysis")
    
    resource_usage: Dict[str, float] = Field(default_factory=dict, description="Resource usage metrics")
    scaling_metrics: Dict[str, float] = Field(default_factory=dict, description="Scaling metrics")
    
    recommendations: List[str] = Field(default_factory=list, description="Performance recommendations")
    optimization_suggestions: List[str] = Field(default_factory=list, description="Optimization suggestions")
    
    comparison_baseline: Optional[Dict[str, Any]] = Field(None, description="Comparison with baseline")
    improvement_percentage: Optional[Dict[str, float]] = Field(None, description="Improvement percentages")


class QualityMetrics(BaseModel):
    """Quality metrics schema"""
    
    accuracy_metrics: Dict[str, float] = Field(default_factory=dict, description="Accuracy metrics")
    relevance_metrics: Dict[str, float] = Field(default_factory=dict, description="Relevance metrics")
    
    completeness_metrics: Dict[str, float] = Field(default_factory=dict, description="Completeness metrics")
    consistency_metrics: Dict[str, float] = Field(default_factory=dict, description="Consistency metrics")
    
    safety_metrics: Dict[str, float] = Field(default_factory=dict, description="Safety metrics")
    compliance_metrics: Dict[str, float] = Field(default_factory=dict, description="Compliance metrics")
    
    user_satisfaction_metrics: Dict[str, float] = Field(default_factory=dict, description="User satisfaction metrics")
    business_impact_metrics: Dict[str, float] = Field(default_factory=dict, description="Business impact metrics")
    
    quality_score: float = Field(..., ge=0.0, le=1.0, description="Overall quality score")
    
    @validator('quality_score')
    def validate_quality_score(cls, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError('Quality score must be between 0.0 and 1.0')
        return v


class RegressionTest(BaseModel):
    """Regression test schema"""
    
    test_id: str = Field(..., description="Test ID")
    name: str = Field(..., description="Test name")
    
    baseline_version: str = Field(..., description="Baseline version")
    current_version: str = Field(..., description="Current version")
    
    test_cases: List[str] = Field(..., description="Test cases")
    expected_results: List[str] = Field(..., description="Expected results")
    
    actual_results: List[str] = Field(default_factory=list, description="Actual results")
    differences: List[str] = Field(default_factory=list, description="Differences found")
    
    regression_detected: bool = Field(default=False, description="Whether regression was detected")
    severity: str = Field("low", description="Regression severity")
    
    impact_assessment: str = Field(..., description="Impact assessment")
    fix_recommendations: List[str] = Field(default_factory=list, description="Fix recommendations")
    
    @validator('severity')
    def validate_severity(cls, v):
        valid_severities = ['low', 'medium', 'high', 'critical']
        if v not in valid_severities:
            raise ValueError(f'Severity must be one of {valid_severities}')
        return v
